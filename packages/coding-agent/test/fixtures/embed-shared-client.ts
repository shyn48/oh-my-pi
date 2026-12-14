// Child for mnemopi-embed-shared-daemon.test.ts: one "agent" process with its own HOME. It opens the
// mnemopi embedding unit exactly as MnemopiEmbedClient does (same spec, same daemon choice), pings the
// real worker (a ping never loads a model), reports which daemons it reached, then waits for "exit".
import { closeDaemonClient, daemonClient, daemonClientAt } from "../../src/daemon/client";
import { InferConnection } from "../../src/daemon/modules/infer";
import type { UnitSnapshot } from "../../src/daemon/protocol";
import { embedDaemon, mnemopiEmbedOpenSpec } from "../../src/mnemopi/embed-client";

const cacheDir = process.argv[2]!;
const pong = Promise.withResolvers<void>();
const conn = new InferConnection<{ type: "ping"; id: string }, { type: string; id?: string }>(
	async () => mnemopiEmbedOpenSpec("fast-bge-base-en-v1.5", cacheDir),
	message => {
		if (message.type === "pong") pong.resolve();
	},
	error => pong.reject(error),
	embedDaemon,
);
conn.send({ type: "ping", id: "p" });
await pong.promise;
const own = await daemonClient();
const ownUnits = (await own.request({ op: "list" })).units as UnitSnapshot[];
const dir = process.env.MNEMOPI_EMBED_DAEMON_DIR;
let shared: { pid: number; units: UnitSnapshot[] } | null = null;
try {
	if (dir) {
		const client = await daemonClientAt(dir);
		shared = {
			pid: client.welcome.daemon.pid,
			units: (await client.request({ op: "list" })).units as UnitSnapshot[],
		};
	}
} catch {
	shared = null;
}
const view = (units: UnitSnapshot[]) => units.map(u => ({ kind: u.kind, key: u.key, id: u.id, pids: u.pids }));
console.log(
	JSON.stringify({
		ownPid: own.welcome.daemon.pid,
		own: view(ownUnits),
		shared: shared && { pid: shared.pid, units: view(shared.units) },
	}),
);
for await (const chunk of Bun.stdin.stream()) if (new TextDecoder().decode(chunk).includes("exit")) break;
await conn.close();
await closeDaemonClient();
process.exit(0);
