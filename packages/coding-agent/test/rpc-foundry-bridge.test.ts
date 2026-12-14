/**
 * The Foundry bridge over a live `--mode rpc` child: what Foundry's supervisor depends on byte for byte.
 * A scripted provider turns a user message holding a JSON list of tool calls into those calls, so the real
 * tool wrapper, approval broker and plan mode run without a model.
 */
import { afterEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as path from "node:path";
import { isRecord, readJsonl, TempDir } from "@oh-my-pi/pi-utils";

type Frame = Record<string, unknown>;
type Child = Bun.Subprocess<"pipe", "pipe", "pipe">;

const CLI = path.join(import.meta.dir, "..", "src", "cli.ts");

const SCRIPTED_PROVIDER = `
import { createAssistantMessageEventStream } from "@oh-my-pi/pi-ai";
export default function (pi) {
	pi.registerProvider("scripted", {
		baseUrl: "http://127.0.0.1:9/v1",
		apiKey: "scripted-key",
		api: "scripted-calls",
		models: [{ id: "calls", name: "Scripted calls", reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 32768, maxTokens: 1024 }],
		streamSimple: (model, context) => {
			const stream = createAssistantMessageEventStream();
			const last = context.messages.findLast(entry => entry.role === "user" || entry.role === "toolResult");
			const message = {
				role: "assistant", api: model.api, provider: model.provider, model: model.id,
				usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
				timestamp: Date.now(), content: [{ type: "text", text: "done" }], stopReason: "stop",
			};
			stream.push({ type: "start", partial: message });
			if (last?.role === "user") {
				const text = typeof last.content === "string" ? last.content : last.content.map(part => part.text ?? "").join("");
				// The runtime may add its own text around the prompt: the script is the JSON array of calls inside it.
				const calls = JSON.parse(text.slice(text.indexOf('[{"name"'), text.lastIndexOf("}]") + 2)).map((call, index) => ({ type: "toolCall", id: "call-" + context.messages.length + "-" + index, name: call.name, arguments: call.arguments }));
				message.content = calls;
				message.stopReason = "toolUse";
				calls.forEach((toolCall, contentIndex) => {
					stream.push({ type: "toolcall_start", contentIndex, partial: message });
					stream.push({ type: "toolcall_end", contentIndex, toolCall, partial: message });
				});
			}
			stream.push({ type: "done", reason: message.stopReason, message });
			return stream;
		},
	});
}
`;

interface Rpc {
	child: Child;
	frames: Frame[];
	temp: TempDir;
	send(frame: Frame): void;
	/** Resolves the first frame (searched from `from`) matching `match`, or rejects after `timeoutMs`. */
	wait(match: (frame: Frame) => boolean, timeoutMs?: number, from?: number): Promise<{ frame: Frame; index: number }>;
	request(frame: Frame & { id: string }, timeoutMs?: number): Promise<Frame>;
	close(): Promise<void>;
}

const open: Rpc[] = [];
afterEach(async () => {
	for (const rpc of open.splice(0)) await rpc.close();
});

async function startRpc(extraArgs: string[] = []): Promise<Rpc> {
	const temp = await TempDir.create("rpc-foundry-bridge-");
	const provider = temp.join("scripted.ts");
	await Bun.write(provider, SCRIPTED_PROVIDER);
	const child = Bun.spawn(
		[
			process.execPath,
			CLI,
			"--trusted-extension",
			provider,
			"--mode",
			"rpc",
			"--model",
			"scripted/calls",
			"--session-dir",
			temp.join("sessions"),
			...extraArgs,
		],
		{
			cwd: temp.path(),
			env: {
				PATH: Bun.env.PATH,
				HOME: temp.join("home"),
				PI_CODING_AGENT_DIR: temp.join("agent"),
				XDG_CONFIG_HOME: temp.join("config"),
				XDG_DATA_HOME: temp.join("data"),
				XDG_CACHE_HOME: temp.join("cache"),
				CI: "true",
				PI_NO_TITLE: "1",
				PI_TEST_RUNTIME: "1",
			},
			stdin: "pipe",
			stdout: "pipe",
			stderr: "pipe",
			timeout: 60_000,
		},
	);
	const stderr = new Response(child.stderr).text();
	const frames: Frame[] = [];
	const listeners = new Set<() => void>();
	const reader = (async () => {
		for await (const frame of readJsonl<unknown>(child.stdout)) {
			if (!isRecord(frame)) continue;
			frames.push(frame);
			for (const listener of [...listeners]) listener();
		}
		for (const listener of [...listeners]) listener();
	})();
	const send = (frame: Frame) => {
		child.stdin.write(`${JSON.stringify(frame)}\n`);
		void child.stdin.flush();
	};
	const wait: Rpc["wait"] = (match, timeoutMs = 20_000, from = 0) => {
		const { promise, resolve, reject } = Promise.withResolvers<{ frame: Frame; index: number }>();
		const timer = setTimeout(() => {
			listeners.delete(check);
			reject(
				new Error(
					`no matching frame in ${timeoutMs} ms; frames: ${JSON.stringify(frames.slice(from).map(f => f.type))}`,
				),
			);
		}, timeoutMs);
		function check() {
			const index = frames.findIndex((frame, i) => i >= from && match(frame));
			if (index < 0) return;
			clearTimeout(timer);
			listeners.delete(check);
			resolve({ frame: frames[index]!, index });
		}
		listeners.add(check);
		check();
		return promise;
	};
	const rpc: Rpc = {
		child,
		frames,
		temp,
		send,
		wait,
		async request(frame, timeoutMs) {
			const from = frames.length;
			send(frame);
			return (await wait(f => f.type === "response" && f.id === frame.id, timeoutMs, from)).frame;
		},
		async close() {
			child.stdin.end();
			child.kill();
			await child.exited;
			await reader;
			await stderr;
			await temp.remove();
		},
	};
	open.push(rpc);
	await wait(f => f.type === "ready", 40_000);
	return rpc;
}

const calls = (...list: Array<{ name: string; arguments: Record<string, unknown> }>) => JSON.stringify(list);

describe("get_state.foundryBridge", () => {
	it("carries the exact marker the Foundry supervisor checks", async () => {
		const rpc = await startRpc();
		const state = await rpc.request({ id: "s", type: "get_state" });
		expect(state.success).toBe(true);
		expect((state.data as Frame).foundryBridge).toEqual({ protocol: 1, approvals: "select-meta-v1" });
	}, 90_000);
});

describe("tool approval over RPC", () => {
	it("asks with exactly Approve/Deny and a meta that binds the prompt to its call, and runs only on an exact Approve", async () => {
		const rpc = await startRpc(["--approval-mode", "always-ask"]);
		const target = path.join(rpc.temp.path(), "approved.txt");
		const message = calls({ name: "write", arguments: { path: target, content: "hi\n" } });
		const from = rpc.frames.length;
		rpc.send({ id: "p1", type: "prompt", message });
		const { frame: select } = await rpc.wait(
			f => f.type === "extension_ui_request" && f.method === "select",
			30_000,
			from,
		);
		const start = rpc.frames.find((f, i) => i >= from && f.type === "tool_execution_start");
		expect(select.options).toEqual(["Approve", "Deny"]);
		expect(String(select.title)).toStartWith("Allow tool: write");
		expect(select.approval).toBe(true);
		expect(select.meta).toEqual({
			kind: "tool_approval",
			toolCallId: start?.toolCallId,
			toolName: "write",
			approvalMode: "always-ask",
		});
		// No event announces a tool that did not run: give it the time it would need.
		await Bun.sleep(300);
		expect(fs.existsSync(target)).toBe(false);

		// Fail closed: a near miss is a denial, not an approval.
		rpc.send({ type: "extension_ui_response", id: select.id, value: "approve" });
		await rpc.wait(f => f.type === "prompt_result" && f.id === "p1", 20_000, from);
		expect(fs.existsSync(target)).toBe(false);

		const from2 = rpc.frames.length;
		rpc.send({ id: "p2", type: "prompt", message });
		const second = await rpc.wait(f => f.type === "extension_ui_request" && f.method === "select", 30_000, from2);
		rpc.send({ type: "extension_ui_response", id: second.frame.id, value: "Approve" });
		await rpc.wait(f => f.type === "prompt_result" && f.id === "p2", 20_000, from2);
		expect(fs.readFileSync(target, "utf8")).toBe("hi\n");
	}, 120_000);

	it("an abort while an approval is pending is answered at once and cancels the dialog", async () => {
		const rpc = await startRpc(["--approval-mode", "always-ask"]);
		const target = path.join(rpc.temp.path(), "aborted.txt");
		const from = rpc.frames.length;
		rpc.send({
			id: "p1",
			type: "prompt",
			message: calls({ name: "write", arguments: { path: target, content: "x" } }),
		});
		const { frame: select } = await rpc.wait(
			f => f.type === "extension_ui_request" && f.method === "select",
			30_000,
			from,
		);
		const started = Date.now();
		const response = await rpc.request({ id: "abort1", type: "abort" }, 5_000);
		expect(response.success).toBe(true);
		expect(Date.now() - started).toBeLessThan(1_000);
		const cancel = await rpc.wait(
			f => f.type === "extension_ui_request" && f.method === "cancel" && f.targetId === select.id,
			5_000,
			from,
		);
		expect(cancel.frame).toBeDefined();
		const result = await rpc.wait(f => f.type === "prompt_result" && f.id === "p1", 20_000, from);
		expect(result.frame.status).toBe("aborted");
		// A late Approve for the dead request does nothing.
		rpc.send({ type: "extension_ui_response", id: select.id, value: "Approve" });
		await Bun.sleep(500);
		expect(fs.existsSync(target)).toBe(false);
		const state = await rpc.request({ id: "s", type: "get_state" });
		expect((state.data as Frame).isStreaming).toBe(false);
	}, 120_000);
});
