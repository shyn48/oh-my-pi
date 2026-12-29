import { Database } from "bun:sqlite";
import { afterEach, beforeEach, describe, expect, it, setSystemTime, vi } from "bun:test";
import * as path from "node:path";
import { Agent } from "@oh-my-pi/pi-agent-core";
import type { ApiKey, AuthStorageOptions, Context, SimpleStreamOptions } from "@oh-my-pi/pi-ai";
import { unregisterCustomApis } from "@oh-my-pi/pi-ai/api-registry";
import * as envApiKey from "@oh-my-pi/pi-ai/env-api-key";
import { createMockModel, type MockModel, registerMockApi } from "@oh-my-pi/pi-ai/providers/mock";
import * as aiStream from "@oh-my-pi/pi-ai/stream";
import type { Model } from "@oh-my-pi/pi-catalog/types";
import { ModelRegistry } from "@oh-my-pi/pi-coding-agent/config/model-registry";
import { Settings } from "@oh-my-pi/pi-coding-agent/config/settings";
import { AgentSession } from "@oh-my-pi/pi-coding-agent/session/agent-session";
import type { InitialRetryFallbackState } from "@oh-my-pi/pi-coding-agent/session/agent-session-types";
import { AuthStorage, SqliteAuthCredentialStore } from "@oh-my-pi/pi-coding-agent/session/auth-storage";
import { getRestorableSessionModels } from "@oh-my-pi/pi-coding-agent/session/session-context";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import { TempDir } from "@oh-my-pi/pi-utils";
import { bundled, recordEvents, SONNET, sel, turn } from "./helpers/retry-fallback-harness";

const MOCK_API_SOURCE = "account-pool-usage-fallback-test";
const CODEX = "openai-codex/gpt-5.6-sol";
const TOKEN_URL = "https://platform.claude.com/v1/oauth/token";
const USAGE_URL = "https://api.anthropic.com/api/oauth/usage";
const ACCOUNTS = ["a", "b", "c"] as const;
type Account = (typeof ACCOUNTS)[number];

/** `five_hour` utilisation in percent; `seven_day` stays at 10. */
const usageBody = (fiveHourPercent: number) => ({
	five_hour: { utilization: fiveHourPercent, resets_at: new Date(Date.now() + 3_600_000).toISOString() },
	seven_day: { utilization: 10, resets_at: new Date(Date.now() + 86_400_000).toISOString() },
});

const forbidden = () =>
	Response.json({ error: { type: "permission_error", message: "Request not allowed" } }, { status: 403 });

/** What each account's Claude usage endpoint says; unset accounts get 403. */
type UsageScript = Record<Account, () => Response>;

function bearerOf(options: SimpleStreamOptions | undefined): string {
	const apiKey = options?.apiKey as ApiKey | undefined;
	const resolved = typeof apiKey === "function" ? apiKey({ lastChance: false, error: undefined }) : apiKey;
	const bearer =
		typeof resolved === "string" ? resolved : resolved && "apiKey" in resolved ? resolved.apiKey : undefined;
	if (typeof bearer !== "string") throw new Error("Expected API key to be resolved before streaming");
	return bearer;
}

describe("account pool and usage-aware startup fallback (fake token + usage endpoints, scripted model)", () => {
	let tempDir: TempDir;
	let session: AgentSession | undefined;
	const storages: AuthStorage[] = [];
	const net = { tokenCalls: 0, tokenOk: false, usageCalls: [] as string[], usage: {} as UsageScript };

	beforeEach(() => {
		tempDir = TempDir.createSync("pi-account-pool-fallback-");
		net.tokenCalls = 0;
		net.tokenOk = false;
		net.usageCalls = [];
		net.usage = { a: forbidden, b: forbidden, c: forbidden };
		vi.spyOn(envApiKey, "getEnvApiKey").mockReturnValue(undefined);
		// Only the Anthropic token endpoint is faked: anything else reaching the network is a test bug.
		vi.spyOn(globalThis, "fetch").mockImplementation((async (input: string | URL | Request) => {
			const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
			if (url === TOKEN_URL) {
				net.tokenCalls++;
				if (!net.tokenOk) return forbidden();
				return Response.json({
					access_token: `access-${net.tokenCalls}`,
					refresh_token: `refresh-${net.tokenCalls}`,
					expires_in: 3600,
				});
			}
			throw new Error(`unexpected network access: ${url}`);
		}) as unknown as typeof fetch);
	});

	afterEach(async () => {
		setSystemTime();
		if (session) {
			await session.dispose();
			session = undefined;
		}
		for (const storage of storages.splice(0)) storage.close();
		unregisterCustomApis(MOCK_API_SOURCE);
		vi.restoreAllMocks();
		tempDir.removeSync();
	});

	const usageFetch = (async (input: string | URL | Request, init?: RequestInit) => {
		const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
		const token = new Headers(init?.headers).get("authorization")?.replace(/^Bearer /, "") ?? "";
		if (url !== USAGE_URL) return new Response("{}", { status: 404 });
		net.usageCalls.push(token);
		const account = token.replace(/^access-/, "") as Account;
		return (net.usage[account] ?? forbidden)();
	}) as unknown as typeof fetch;

	/** Three Anthropic OAuth logins; `expired` ones need a token refresh before any use. */
	async function storage(
		expired: boolean,
		store = new SqliteAuthCredentialStore(new Database(":memory:")),
		options: AuthStorageOptions = {},
	): Promise<AuthStorage> {
		const auth = new AuthStorage(store, { usageFetch, copilotBillingProbe: false, ...options });
		storages.push(auth);
		await auth.credentials.reload();
		if (auth.credentials.list("anthropic").length === 0) {
			await auth.credentials.set(
				"anthropic",
				ACCOUNTS.map(id => ({
					type: "oauth" as const,
					access: `access-${id}`,
					refresh: `refresh-${id}`,
					expires: expired ? Date.now() - 60_000 : Date.now() + 3_600_000,
					accountId: `account-${id}`,
					email: `${id}@example.com`,
					orgId: `org-${id}`,
				})),
			);
		}
		auth.keys.setRuntime("openai-codex", "codex-test-key");
		return auth;
	}

	interface Setup {
		auth: AuthStorage;
		/** Start on this model, as a start-up usage fallback does, with the fallback state it hands the session. */
		startup?: InitialRetryFallbackState & { model: string };
		sessionManager?: SessionManager;
		settings?: Readonly<Record<string, unknown>>;
		/** Bearer-aware scripted replies; default `ok:<selector>`. */
		reply?: (
			model: Model,
			bearer: string,
			call: number,
		) => { content?: string[]; stopReason?: "error"; errorMessage?: string };
	}

	function open({ auth, startup, sessionManager, settings: overrides, reply }: Setup) {
		const model = bundled(startup?.model ?? SONNET);
		const registry = new ModelRegistry(auth, path.join(tempDir.path(), "models.yml"));
		const requested: { model: string; bearer: string }[] = [];
		const mocks = new Map<string, MockModel>();
		registerMockApi(MOCK_API_SOURCE);
		const mockFor = (target: Model) => {
			let mock = mocks.get(sel(target));
			if (!mock) {
				mock = createMockModel({
					id: target.id,
					provider: target.provider,
					handler: (_context: Context, options?: SimpleStreamOptions) => {
						const bearer = bearerOf(options);
						requested.push({ model: sel(target), bearer });
						return reply?.(target, bearer, requested.length) ?? { content: [`ok:${sel(target)}`] };
					},
				});
				mocks.set(sel(target), mock);
			}
			return mock;
		};
		const sessionId = "pool-session";
		const agent: Agent = new Agent({
			getApiKey: target => registry.resolver(target, sessionId),
			sessionId,
			initialState: { model, systemPrompt: ["Test"], tools: [], messages: [] },
			streamFn: (target, context, options) => aiStream.streamSimple(mockFor(target), context, options),
		});
		const settings = Settings.isolated({
			"compaction.enabled": false,
			"retry.baseDelayMs": 1,
			"retry.maxRetries": 2,
			"retry.modelFallback": true,
			"retry.usageAwareFallback": true,
			"retry.fallbackChains": { default: [CODEX] },
			...overrides,
		});
		settings.setModelRole("default", startup?.originalSelector ?? sel(model));
		session = new AgentSession({
			agent,
			sessionManager: sessionManager ?? SessionManager.inMemory(),
			settings,
			modelRegistry: registry,
			providerSessionId: sessionId,
			...(startup ? { initialRetryFallback: startup } : {}),
		});
		return { session, registry, requested, events: recordEvents(session), settings };
	}

	// 1. One account exhausted or blocked, two with room.
	describe("pool with an unusable account", () => {
		it("starts on a sibling account when one account's usage window is exhausted", async () => {
			net.usage = {
				a: () => Response.json(usageBody(100)),
				b: () => Response.json(usageBody(30)),
				c: () => Response.json(usageBody(40)),
			};
			const { session, requested, events } = open({ auth: await storage(false) });
			await turn(session, "Go");
			expect(requested.map(call => call.model)).toEqual([SONNET]);
			expect(requested[0].bearer).not.toBe("access-a");
			expect(events("retry_fallback_applied")).toEqual([]);
			expect(sel(session.model!)).toBe(SONNET);
		});

		it("stays on Anthropic and rotates to a sibling when the request itself hits one account's limit", async () => {
			net.usage = {
				a: () => Response.json(usageBody(10)),
				b: () => Response.json(usageBody(20)),
				c: () => Response.json(usageBody(30)),
			};
			const { session, requested, events } = open({
				auth: await storage(false),
				reply: (_model, bearer) =>
					bearer === "access-a"
						? {
								stopReason: "error",
								errorMessage:
									'429 {"type":"error","error":{"type":"rate_limit_error","message":"This request would exceed your account\'s rate limit."}}',
							}
						: { content: ["served by a sibling"] },
			});
			await turn(session, "Go");
			expect(requested.every(call => call.model === SONNET)).toBe(true);
			expect(requested.at(-1)?.bearer).not.toBe("access-a");
			expect(events("retry_fallback_applied")).toEqual([]);
			expect(session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
		});
	});

	// 2. Usage lookup and token refresh both fail with 403 for every account.
	describe("every account fails usage lookup (and token refresh) with 403", () => {
		it("does not read a 403 usage lookup as an exhausted quota", async () => {
			const auth = await storage(false);
			const health = await auth.health.model("anthropic", { modelId: "claude-sonnet-4-5", reserveFraction: 0.1 });
			expect(health.state).toBe("unknown");
			expect(health.accounts.map(account => account.state)).toEqual(["unknown", "unknown", "unknown"]);
		});

		it("sends the first request to a pool account when only the usage lookup is forbidden", async () => {
			const { session, requested, events } = open({ auth: await storage(false) });
			await turn(session, "Go");
			expect(net.usageCalls.length).toBeGreaterThan(0);
			expect(requested.map(call => call.model)).toEqual([SONNET]);
			expect(events("retry_fallback_applied")).toEqual([]);
		});

		it("tries the pool's accounts before any fallback when token refresh is forbidden too, and the fallback is not pinned", async () => {
			const store = new SqliteAuthCredentialStore(new Database(":memory:"));
			const { session, requested, events } = open({ auth: await storage(true, store) });
			// Start-up usage health is unknown, so nothing is skipped on the strength of it.
			await turn(session, "Go");
			expect(net.tokenCalls).toBeGreaterThanOrEqual(ACCOUNTS.length);
			expect(events("retry_fallback_applied")).toEqual([
				expect.objectContaining({ to: CODEX, reason: expect.stringContaining("no credential for anthropic") }),
			]);
			expect(requested.map(call => call.model)).toEqual([CODEX]);
			// Unpinned: once the refresh-failure blocks expire and the token endpoint works, the primary is back.
			net.tokenOk = true;
			setSystemTime(new Date(Date.now() + 10 * 60_000));
			await turn(session, "Again");
			expect(requested.at(-1)?.model).toBe(SONNET);
			expect(sel(session.model!)).toBe(SONNET);
		});
	});

	// 3. Return to the primary after a start-up fallback.
	describe("a usage-preflight fallback", () => {
		/** Refresh failures leave 5 minute blocks in the store; a restart inside them finds every account blocked. */
		async function restartInsideBlockWindow() {
			const store = new SqliteAuthCredentialStore(new Database(":memory:"));
			const before = open({ auth: await storage(true, store) });
			await turn(before.session, "Go");
			await before.session.dispose();
			session = undefined;
			const after = open({ auth: await storage(true, store) });
			await turn(after.session, "Go again");
			expect(after.events("retry_fallback_applied")).toEqual([
				expect.objectContaining({ to: CODEX, reason: expect.stringContaining("Usage preflight") }),
			]);
			expect(after.requested.map(call => call.model)).toEqual([CODEX]);
			return after;
		}
		const recovered = () => {
			net.tokenOk = true;
			net.usage = {
				a: () => Response.json(usageBody(10)),
				b: () => Response.json(usageBody(10)),
				c: () => Response.json(usageBody(10)),
			};
		};

		it("stays on the fallback while every account is still blocked", async () => {
			const { session, requested } = await restartInsideBlockWindow();
			recovered();
			setSystemTime(new Date(Date.now() + 60_000));
			await turn(session, "Still blocked");
			expect(requested.map(call => call.model)).toEqual([CODEX, CODEX]);
		});

		it("returns to the primary once the accounts are usable again, without a restart", async () => {
			const { session, requested } = await restartInsideBlockWindow();
			recovered();
			setSystemTime(new Date(Date.now() + 30 * 60_000));
			await turn(session, "Later");
			expect(requested.at(-1)?.model).toBe(SONNET);
			expect(sel(session.model!)).toBe(SONNET);
		});

		it("keeps the fallback after the block window when usage stays unknown and the primary cannot authenticate", async () => {
			const { session, requested } = await restartInsideBlockWindow();
			setSystemTime(new Date(Date.now() + 30 * 60_000));
			await turn(session, "Later, tokens still refused");
			expect(requested.map(call => call.model)).toEqual([CODEX, CODEX]);
		});

		it("a start-up fallback taken for usage health also returns to the primary once it is usable", async () => {
			net.usage = {
				a: () => Response.json(usageBody(10)),
				b: () => Response.json(usageBody(10)),
				c: () => Response.json(usageBody(10)),
			};
			const { session, requested } = open({
				auth: await storage(false),
				startup: {
					model: CODEX,
					role: "default",
					originalSelector: SONNET,
					originalThinkingLevel: undefined,
					usageResetAt: null,
				},
			});
			await turn(session, "Go");
			expect(requested.map(call => call.model)).toEqual([SONNET]);
		});

		it("is not inherited by a resumed session: the saved session restores the primary", async () => {
			const sessionManager = SessionManager.inMemory();
			// What `createAgentSession` records for a new session's starting model.
			sessionManager.appendModelChange(SONNET);
			const { session } = open({ auth: await storage(true), sessionManager });
			await turn(session, "Go");
			expect(sel(session.model!)).toBe(CODEX);
			const saved = sessionManager.buildSessionContext().models;
			expect(getRestorableSessionModels(saved, sessionManager.getLastModelChangeRole())).toEqual([SONNET]);
		});
	});
});
