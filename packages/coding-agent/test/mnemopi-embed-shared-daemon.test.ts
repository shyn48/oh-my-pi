// Foundry runs each agent with a private HOME, and omp runs one daemon per HOME. These tests run two such
// "agents" as real processes over real sockets: with MNEMOPI_EMBED_DAEMON_DIR set they reach ONE embedding
// unit (one worker process) on a shared daemon, while each keeps its own daemon for everything else; when the
// shared dir is unusable an agent still embeds, with its own daemon.
import { afterEach, describe, expect, it } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const FIXTURE = path.join(import.meta.dir, "fixtures", "embed-shared-client.ts");
type Report = {
	ownPid: number;
	own: { kind: string; key: string; id: string; pids: number[] }[];
	shared: { pid: number; units: { kind: string; key: string; id: string; pids: number[] }[] } | null;
};

const roots: string[] = [];
const pids = new Set<number>();
afterEach(() => {
	// Only processes this test learned the pid of: the agents' daemons and the embed workers.
	for (const pid of pids) {
		try {
			process.kill(pid, "SIGKILL");
		} catch {}
	}
	pids.clear();
	for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true });
});

function agent(root: string, name: string, sharedDir: string, cacheDir: string) {
	const home = path.join(root, name);
	fs.mkdirSync(path.join(home, ".omp", "agent"), { recursive: true });
	const env: Record<string, string> = {
		PATH: process.env.PATH ?? "",
		HOME: home,
		PI_CODING_AGENT_DIR: path.join(home, ".omp", "agent"),
		TMPDIR: path.join(home, "tmp"),
		MNEMOPI_EMBED_DAEMON_DIR: sharedDir,
		OMP_MNEMOPI_EMBED_IDLE_MS: "1000",
		NO_COLOR: "1",
	};
	fs.mkdirSync(env.TMPDIR!, { recursive: true });
	const child = Bun.spawn([process.execPath, FIXTURE, cacheDir], {
		env,
		stdin: "pipe",
		stdout: "pipe",
		stderr: "pipe",
	});
	const report = (async () => {
		const reader = child.stdout.getReader();
		let text = "";
		for (;;) {
			const { value, done } = await reader.read();
			if (done) throw new Error(`${name} exited before reporting: ${await new Response(child.stderr).text()}`);
			text += new TextDecoder().decode(value);
			const line = text.split("\n").find(l => l.startsWith("{"));
			if (line) return JSON.parse(line) as Report;
		}
	})();
	return { child, report, stop: () => child.stdin.write("exit\n") };
}

function track(r: Report): void {
	pids.add(r.ownPid);
	for (const u of r.own) for (const p of u.pids) pids.add(p);
	if (r.shared) {
		pids.add(r.shared.pid);
		for (const u of r.shared.units) for (const p of u.pids) pids.add(p);
	}
}

describe("mnemopi embedding shared across agent homes", () => {
	it("two agents with private homes reach one embedding worker and keep their own daemons apart", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "emb-"));
		roots.push(root);
		const shared = path.join(root, "shared");
		fs.mkdirSync(shared, { mode: 0o700 });
		const cache = path.join(root, "models");
		fs.mkdirSync(cache);
		const a = agent(root, "a", shared, cache);
		const b = agent(root, "b", shared, cache);
		const [ra, rb] = await Promise.all([a.report, b.report]);
		track(ra);
		track(rb);
		// One shared daemon, one embedding unit, one worker process, opened by both.
		expect(ra.shared?.pid).toBeDefined();
		expect(rb.shared?.pid).toBe(ra.shared!.pid);
		const embedUnits = rb.shared!.units.filter(u => u.kind === "infer");
		expect(embedUnits).toHaveLength(1);
		expect(embedUnits[0]!.key.startsWith("embed:")).toBe(true);
		expect(embedUnits[0]!.pids).toHaveLength(1);
		// The shared daemon runs embedding and nothing else: no agent's mesh, lease or tool unit is there.
		expect(rb.shared!.units.every(u => u.kind === "infer")).toBe(true);
		// Everything else stays per agent: two different daemons, neither the shared one, neither holding an embed unit.
		expect(ra.ownPid).not.toBe(rb.ownPid);
		expect([ra.ownPid, rb.ownPid]).not.toContain(ra.shared!.pid);
		expect([...ra.own, ...rb.own].some(u => u.kind === "infer")).toBe(false);
		a.stop();
		b.stop();
		await Promise.all([a.child.exited, b.child.exited]);
	}, 60_000);

	it("an unusable shared dir degrades to the agent's own daemon instead of failing the embed", async () => {
		const root = fs.mkdtempSync(path.join(os.tmpdir(), "emb-"));
		roots.push(root);
		const notADir = path.join(root, "file");
		fs.writeFileSync(notADir, "");
		const cache = path.join(root, "models");
		fs.mkdirSync(cache);
		const a = agent(root, "a", path.join(notADir, "shared"), cache);
		const ra = await a.report;
		track(ra);
		expect(ra.shared).toBeNull();
		expect(ra.own.filter(u => u.kind === "infer")).toHaveLength(1);
		a.stop();
		const stderr = await new Response(a.child.stderr).text();
		await a.child.exited;
		// The fall-back is announced where an operator looks; the logger writes to the agent's log file, not stderr,
		// so the proof here is the behaviour above.
		void stderr;
	}, 60_000);
});
