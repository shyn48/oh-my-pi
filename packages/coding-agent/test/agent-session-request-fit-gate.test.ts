import { describe, expect, it } from "bun:test";
import { createMockModel, type MockModelOptions, type MockResponse } from "@oh-my-pi/pi-ai/providers/mock";
import { convertToLlm } from "@oh-my-pi/pi-coding-agent/session/messages";
import { SessionManager } from "@oh-my-pi/pi-coding-agent/session/session-manager";
import { toolCallResponse, useSessionHarness, stubTool } from "./helpers/agent-session-8";

const WINDOW = 32_000;
const STOPPED = "Stopped before the next model request";

/** ~300 KB of distinct lines: several windows of tokens, and heavy enough for the elide rescue to offload. */
const HUGE = Array.from(
	{ length: 6000 },
	(_, i) => `line ${String(i).padStart(5, "0")} lorem ipsum dolor sit amet consectetur`,
).join("\n");

/** Every request the model received must carry fewer tokens than the window; the harness model never rejects one. */
function requestChars(mock: { calls: { context: { messages: unknown[] } }[] }): number[] {
	return mock.calls.map(call => JSON.stringify(call.context.messages).length);
}

describe("AgentSession request-fit gate", () => {
	const harness = useSessionHarness();

	function createSession(options: MockModelOptions, settings: Record<string, unknown>, tools = [stubTool("noop")]) {
		harness.authStorage.keys.setRuntime("mock", "test-key");
		const mock = createMockModel({ contextWindow: WINDOW, ...options });
		const { session } = harness.create({
			mock,
			model: mock,
			sessionManager: SessionManager.inMemory(harness.cwd),
			tools,
			agent: { convertToLlm },
			settings: { "compaction.methodOrder": ["soft"], "todo.enabled": false, ...settings },
		});
		return { session, mock };
	}

	const bigToolLoop: MockResponse[] = [toolCallResponse("big", {}, "big-1"), { content: ["done"] }];
	const bigTool = stubTool("big", async () => ({ content: [{ type: "text", text: HUGE }] }));

	it("elides oversized tool output before the next request instead of sending it", async () => {
		const { session, mock } = createSession({ responses: bigToolLoop }, { "compaction.enabled": true }, [bigTool]);

		await session.prompt("run the big tool");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(2);
		expect(requestChars(mock)[1]).toBeLessThan(HUGE.length / 2);
		expect(session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
	});

	it("stops the run with an explicit error when maintenance is off and the next request would not fit", async () => {
		const { session, mock } = createSession({ responses: bigToolLoop }, { "compaction.enabled": false }, [bigTool]);

		await session.prompt("run the big tool");
		await session.waitForIdle();

		// Only the request that asked for the tool went out; the over-window follow-up was refused.
		expect(mock.calls).toHaveLength(1);
		const last = session.messages.at(-1);
		expect(last).toMatchObject({ role: "assistant", stopReason: "error" });
		expect(JSON.stringify(last)).toContain(STOPPED);
		expect(JSON.stringify(last)).toContain("maintenance is off");
		expect(JSON.stringify(last)).toContain("32,000-token window");
	});

	it("refuses a first prompt that alone exceeds the window when maintenance is off", async () => {
		const { session, mock } = createSession(
			{ responses: [{ content: ["never sent"] }] },
			{ "compaction.enabled": false },
		);

		const outcome = await session.prompt(HUGE).then(
			() => undefined,
			error => error as Error,
		);

		expect(mock.calls).toHaveLength(0);
		expect(`${outcome?.message ?? ""}${JSON.stringify(session.messages.at(-1))}`).toContain(STOPPED);
	});

	it("sends a request that fits without any rescue", async () => {
		const { session, mock } = createSession(
			{ responses: [toolCallResponse("noop", {}, "n-1"), { content: ["done"] }] },
			{ "compaction.enabled": false },
		);

		await session.prompt("small");
		await session.waitForIdle();

		expect(mock.calls).toHaveLength(2);
		expect(session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
	});
});
