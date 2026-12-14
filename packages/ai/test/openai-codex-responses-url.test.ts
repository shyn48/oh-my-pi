import { describe, expect, it } from "bun:test";
import { resolveCodexResponsesUrl } from "@oh-my-pi/pi-ai/providers/openai-codex-responses";

describe("resolveCodexResponsesUrl", () => {
	it("appends /codex/responses to a bare host", () => {
		expect(resolveCodexResponsesUrl("https://example.test/backend-api/")).toBe(
			"https://example.test/backend-api/codex/responses",
		);
	});

	it("completes a base that ends in /codex", () => {
		expect(resolveCodexResponsesUrl("https://example.test/backend-api/codex")).toBe(
			"https://example.test/backend-api/codex/responses",
		);
	});

	it("uses a base that already names /codex/responses as is", () => {
		expect(resolveCodexResponsesUrl("https://example.test/backend-api/codex/responses/")).toBe(
			"https://example.test/backend-api/codex/responses",
		);
	});

	// A local gateway (Foundry's Caveman proxy) serves /chatgpt/responses, the path Codex CLI posts to.
	it("uses a base that already ends in /responses as is", () => {
		expect(resolveCodexResponsesUrl("http://127.0.0.1:4717/chatgpt/responses")).toBe(
			"http://127.0.0.1:4717/chatgpt/responses",
		);
	});
});
