import { describe, expect, it } from "bun:test";
import {
	applied,
	GPT4O,
	MINI,
	type Responder,
	SONNET,
	sel,
	turn,
	useRetryFallbackHarness,
} from "./helpers/retry-fallback-harness";

const FIRST_EVENT = "Anthropic stream timed out while waiting for the first event";
const NOTICE_TYPE = "model-fallback-notice";

describe("first-event timeout failover", () => {
	const h = useRetryFallbackHarness();

	it("retries once on the same route, then walks the chain whatever retry.fallbackOn says", async () => {
		const { session, requested, events, sessionManager, contexts } = h.fallback({
			chains: [MINI],
			settings: { "retry.fallbackOn": "usage-limit", "retry.maxRetries": 5 },
			respond: { [SONNET]: { throw: FIRST_EVENT } },
		});

		await turn(session, "hello");

		expect(requested).toEqual([SONNET, SONNET, MINI]);
		expect(sel(session.model!)).toBe(MINI);
		expect(events("retry_fallback_applied")).toEqual([applied(SONNET, MINI, "default", FIRST_EVENT)]);

		// The reason survives in the transcript, but no model request ever carries it.
		const notices = sessionManager
			.getEntries()
			.filter(entry => entry.type === "custom_message" && entry.customType === NOTICE_TYPE);
		expect(notices).toHaveLength(1);
		expect(JSON.stringify(notices[0])).toMatch(/2 consecutive first-event timeouts/);
		expect(JSON.stringify(contexts.at(-1))).not.toContain("consecutive first-event");
	});

	it("also waits one retry before switching under the default retry.fallbackOn", async () => {
		const { session, requested } = h.fallback({
			chains: [MINI],
			respond: { [SONNET]: { throw: FIRST_EVENT } },
		});

		await turn(session);

		expect(requested).toEqual([SONNET, SONNET, MINI]);
	});

	it("does not fail over when the timeouts are not consecutive", async () => {
		const respond: Responder = (_model, call) =>
			call.attempt % 2 === 0 ? { throw: FIRST_EVENT } : { content: ["answer"] };
		const { session, requested } = h.fallback({
			chains: [MINI],
			settings: { "retry.fallbackOn": "usage-limit" },
			respond,
		});

		await turn(session, "one");
		await turn(session, "two");

		expect(requested).toEqual([SONNET, SONNET, SONNET, SONNET]);
		expect(sel(session.model!)).toBe(SONNET);
	});

	it("visits each model once and ends the turn explicitly when no fallback is left", async () => {
		const { session, requested } = h.fallback({
			chains: [MINI, GPT4O],
			settings: { "retry.maxRetries": 10 },
			respond: { [SONNET]: { throw: FIRST_EVENT }, [MINI]: { throw: FIRST_EVENT }, [GPT4O]: { throw: FIRST_EVENT } },
		});

		await turn(session);

		expect(requested).toEqual([SONNET, SONNET, MINI, MINI, GPT4O, GPT4O]);
		const last = session.messages.at(-1);
		expect(last).toMatchObject({ role: "assistant", stopReason: "error" });
		expect(JSON.stringify(last)).toMatch(/no eligible fallback model is available/);
	});

	it("does not alternate between models whose chains name each other", async () => {
		const { session, requested } = h.fallback({
			chains: { [SONNET]: [MINI], [MINI]: [SONNET] },
			settings: { "retry.maxRetries": 10 },
			respond: { [SONNET]: { throw: FIRST_EVENT }, [MINI]: { throw: FIRST_EVENT } },
		});

		await turn(session);

		expect(requested).toEqual([SONNET, SONNET, MINI, MINI]);
	});

	it("keeps the ordinary retry budget when retry.modelFallback is off", async () => {
		const { session, requested } = h.fallback({
			chains: [MINI],
			settings: { "retry.modelFallback": false, "retry.maxRetries": 3 },
			respond: { [SONNET]: { throw: FIRST_EVENT } },
		});

		await turn(session);

		expect(requested).toEqual([SONNET, SONNET, SONNET, SONNET]);
		expect(sel(session.model!)).toBe(SONNET);
	});
});
