/**
 * Several omp processes with private HOMEs can share one daemon (`OMP_DAEMON_DIR`). Their model
 * caches are then symlinks to one shared directory, so the embed unit must be keyed by the
 * canonical path, and every request must name that path instead of leaving the worker to resolve a
 * default from the environment of whichever process launched it.
 */
import { afterEach, beforeEach, expect, it, spyOn } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { getFastembedCacheDir } from "@oh-my-pi/pi-utils";
import * as daemonClientModule from "../src/daemon/client";
import type { DaemonClient } from "../src/daemon/protocol";
import { MnemopiEmbedClient, mnemopiEmbedCacheDir, mnemopiEmbedUnitKey } from "../src/mnemopi/embed-client";

// These tests spy on this process's own daemon; a shared embedding dir inherited from the caller would bypass it.
delete process.env.MNEMOPI_EMBED_DAEMON_DIR;

let root: string;
let real: string;
const restores: Array<{ mockRestore(): void }> = [];

beforeEach(() => {
	root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "omp-embed-cache-")));
	real = path.join(root, "shared-cache");
	fs.mkdirSync(real);
	fs.symlinkSync(real, path.join(root, "home-a"));
	fs.symlinkSync(real, path.join(root, "home-b"));
});

afterEach(() => {
	for (const restore of restores.splice(0)) restore.mockRestore();
	fs.rmSync(root, { recursive: true, force: true });
});

/** A daemon client that records each unit open and answers every `init` with `ready`. */
function fakeDaemon(): { openedKeys: string[]; sent: Array<Record<string, unknown>> } {
	const openedKeys: string[] = [];
	const sent: Array<Record<string, unknown>> = [];
	const client = {
		open: async (request: { key: string }) => {
			openedKeys.push(request.key);
			return { unit: { id: `unit-${request.key}` }, lease: "lease", created: true };
		},
		attach: async () => {
			let onData: (chunk: Uint8Array) => void = () => {};
			return {
				unref() {},
				close() {},
				start(handler: (chunk: Uint8Array) => void) {
					onData = handler;
				},
				send(line: string) {
					const request = JSON.parse(line) as { id: string } & Record<string, unknown>;
					sent.push(request);
					queueMicrotask(() =>
						onData(new TextEncoder().encode(`${JSON.stringify({ type: "ready", id: request.id })}\n`)),
					);
					return true;
				},
			};
		},
		release: async () => {},
		onReconnect: () => () => {},
	} as unknown as DaemonClient;
	restores.push(spyOn(daemonClientModule, "daemonClient").mockResolvedValue(client));
	return { openedKeys, sent };
}

it("keys the unit by the canonical cache dir, so symlinked aliases share one unit", () => {
	const model = "fast-bge-base-en-v1.5";
	expect(mnemopiEmbedCacheDir(path.join(root, "home-a"))).toBe(real);
	expect(mnemopiEmbedUnitKey(model, path.join(root, "home-a"))).toBe(mnemopiEmbedUnitKey(model, real));
	expect(mnemopiEmbedUnitKey(model, path.join(root, "home-a"))).toBe(
		mnemopiEmbedUnitKey(model, path.join(root, "home-b")),
	);
});

it("opens one unit for two aliases of one cache and sends the canonical dir on init", async () => {
	const daemon = fakeDaemon();
	const model = "fast-bge-base-en-v1.5";
	const clientA = new MnemopiEmbedClient();
	const clientB = new MnemopiEmbedClient();
	try {
		expect(await clientA.load(model, path.join(root, "home-a"), 5_000)).toBeUndefined();
		expect(await clientB.load(model, path.join(root, "home-b"), 5_000)).toBeUndefined();
		expect(new Set(daemon.openedKeys).size).toBe(1);
		expect(daemon.sent.map(request => request.cacheDir)).toEqual([real, real]);
	} finally {
		await clientA.terminate();
		await clientB.terminate();
	}
});

it("names the default cache dir explicitly instead of leaving it to the worker's environment", async () => {
	const daemon = fakeDaemon();
	const client = new MnemopiEmbedClient();
	try {
		expect(await client.load("fast-bge-base-en-v1.5", undefined, 5_000)).toBeUndefined();
		expect(daemon.sent).toHaveLength(1);
		expect(daemon.sent[0]?.cacheDir).toBe(mnemopiEmbedCacheDir(getFastembedCacheDir()));
		expect(typeof daemon.sent[0]?.cacheDir).toBe("string");
	} finally {
		await client.terminate();
	}
});
