/**
 * Plan mode for RPC hosts (`--mode rpc` and `--mode rpc-ui`; `--no-ui` hosts get no plan mode).
 *
 * `/plan` enters and leaves plan mode through this controller. While plan mode is on, the agent's
 * `propose` asks the host to approve the plan with an approval-flagged select that names the plan file,
 * so the host can open it. Only an explicit approve answer approves; any other outcome keeps planning.
 * Plan mode belongs to one transcript: a new, switched or forked session, or a reopened one, starts outside it.
 *
 * Foundry (integrations/omp-runtime-foundry) passes a {@link RpcPlanHost}, which changes four things:
 * - each change of the mode is announced, so the host can refuse whatever is not read-only while it is on;
 * - a transcript reopened in plan mode goes back into it: a restarted agent must not gain write access nobody approved;
 * - the human approves the plan whole or not at all, and exactly the text that was shown;
 * - an approved plan is never autosaved: the copy goes through the runtime's own file calls, outside the guarded tools, and follows
 *   a `.omp/plans` symlink a repository ships to any directory the user can write.
 */
import type { AgentToolResult } from "@oh-my-pi/pi-agent-core";
import { logger, prompt } from "@oh-my-pi/pi-utils";
import { normalizePlanTitle, type PlanApprovalDetails, resolveApprovedPlan } from "../../plan-mode/approved-plan";
import { autosaveApprovedPlan } from "../../plan-mode/plan-autosave";
import { listPlanFiles, readPlanFile, resolvePlanFilePath } from "../../plan-mode/plan-files";
import { enterPlanTools, leavePlanTools, type PlanToolSnapshot, snapshotPlanTools } from "../../plan-mode/plan-tools";
import planModeApprovedPrompt from "../../prompts/system/plan-mode-approved.md" with { type: "text" };
import rpcPlanNotApprovedPrompt from "../../prompts/system/rpc-plan-not-approved.md" with { type: "text" };
import { cfgPlanEnabled } from "../../plan-mode/settings";
import type { AgentSession } from "../../session/agent-session";
import type { ModeChangeEntry } from "../../session/session-entries";
import type { SessionManager } from "../../session/session-manager";
import type { PlanProposalHandler } from "../../tools/resolve";
import { ToolError } from "../../tools/tool-errors";

const DEFAULT_PLAN_FILE_URL = "local://PLAN.md";
export const RPC_PLAN_APPROVE_OPTION = "Approve and execute";
export const RPC_PLAN_REFINE_OPTION = "Refine plan";
/** Plan lines the approval title previews; the host opens the plan file for the rest. */
const PREVIEW_LINES = 12;

/**
 * The most plan text (UTF-8 bytes) a {@link RpcPlanHost} shows whole. It caps a preview at 4096 bytes and would cut a longer one; such a plan
 * is never put up for approval, the agent is told to shorten it instead.
 */
const HOST_PLAN_MAX_BYTES = 3500;

/** Foundry: what a host that polices plan mode itself gives the controller. */
export interface RpcPlanHost {
	/** Plan mode is about to be on, or is off again. */
	stateChanged(enabled: boolean): void;
	/** Shows `plan` whole. Resolves whether the human approved it, with what they asked to change. */
	approve(title: string, plan: string, signal: AbortSignal): Promise<{ approved: boolean; feedback?: string }>;
}

export type RpcPlanOp = "get" | "enter" | "exit";

export interface RpcPlanResult {
	enabled: boolean;
	/** The plan file the mode targets; null while it is off. */
	planFilePath: string | null;
}

/** The approval select the controller asks the host to show. */
export interface RpcPlanApprovalRequest {
	title: string;
	options: string[];
	/** Absolute path of the plan file under review. */
	planFilePath: string;
}

/** Shows a plan approval and resolves the picked option, or `undefined` when it was dismissed or aborted. */
export type RpcPlanApprovalPrompt = (
	request: RpcPlanApprovalRequest,
	signal: AbortSignal,
) => Promise<string | undefined>;

/** The session surface plan mode drives: its journal, plan state, proposal handler and tool roster. */
export type RpcPlanSession = Pick<
	AgentSession,
	| "settings"
	| "isStreaming"
	| "getPlanModeState"
	| "setPlanModeState"
	| "setPlanProposalHandler"
	| "setPlanReferencePath"
	| "markPlanReferenceSent"
	| "awaitUserBeforePlanDecision"
	| "sendPlanModeContext"
	| "getEnabledToolNames"
	| "getMountedToolCommandNames"
	| "getAllToolNames"
	| "hasBuiltInTool"
	| "setActiveToolsByName"
	| "restoreNonMCPToolPresentation"
	| "proposeHeadRefresh"
> & {
	sessionManager: Pick<
		SessionManager,
		"appendModeChange" | "getArtifactsDir" | "getSessionId" | "getCwd" | "getBranch"
	>;
};

/** The tool selection before plan mode, restored when it ends. */
interface ToolPresentation extends PlanToolSnapshot {
	/** The transcript plan mode belongs to: a failed restore after a switch moves plan mode to the new one explicitly. */
	sessionId: string;
}

export class RpcPlanController {
	readonly #session: RpcPlanSession;
	readonly #requestApproval: RpcPlanApprovalPrompt;
	readonly #host: RpcPlanHost | undefined;
	/** What `#host` was last told. */
	#announced = false;
	/** Closes the open approval when plan mode ends under it. */
	#review: AbortController | undefined;
	/** The tool selection plan mode replaced; set while plan mode is on. */
	#previousTools: ToolPresentation | undefined;
	/** Bumped each time plan mode is left, so an entry still awaiting can tell a reset or session switch overtook it. */
	#epoch = 0;
	/** The tool restore of a plan mode exit still in flight; entering waits for it before it snapshots the tools. */
	#restoring: Promise<void> | undefined;

	/** The `propose` handler installed while plan mode is on. */
	readonly #onProposal: PlanProposalHandler = (title, signal) => this.#handleProposal(title, signal);

	/**
	 * Creates the plan mode controller of one RPC session.
	 *
	 * @param session the session whose plan mode this controller drives
	 * @param requestApproval shows a plan approval to the host
	 * @param host Foundry's side of plan mode, replacing `requestApproval`; it calls {@link restoreJournaled} once it is ready
	 */
	constructor(session: RpcPlanSession, requestApproval: RpcPlanApprovalPrompt, host?: RpcPlanHost) {
		this.#session = session;
		this.#requestApproval = requestApproval;
		this.#host = host;
		// A transcript reopened in plan mode starts outside it, as a new, switched or forked one does.
		if (!host) this.#leaveJournaledPlanMode();
	}

	/**
	 * Leaves plan mode after the session moved to another transcript; the host calls it from the session's switch
	 * reconciler.
	 *
	 * @returns once plan mode and its tool set are reset
	 */
	async reconcileSessionSwitch(): Promise<void> {
		await this.#reset();
		if (this.#host) await this.restoreJournaled();
		else this.#leaveJournaledPlanMode();
	}

	/** Goes back into the plan mode the transcript's journal ends in, or records its exit when the settings turned plan mode off. */
	async restoreJournaled(): Promise<void> {
		const last = this.#lastModeChange();
		if (last?.mode !== "plan") return;
		if (!cfgPlanEnabled.get(this.#session.settings)) {
			this.#leaveJournaledPlanMode();
			return;
		}
		const planFilePath = last.data?.planFilePath;
		await this.#enter({ planFilePath: typeof planFilePath === "string" ? planFilePath : DEFAULT_PLAN_FILE_URL });
	}

	/** Whether plan mode is on, and the plan file it targets. */
	state(): RpcPlanResult {
		const state = this.#session.getPlanModeState();
		return state?.enabled
			? { enabled: true, planFilePath: state.planFilePath }
			: { enabled: false, planFilePath: null };
	}

	#announce(enabled: boolean): void {
		if (enabled === this.#announced) return;
		this.#announced = enabled;
		this.#host?.stateChanged(enabled);
	}

	/**
	 * Enters or leaves plan mode; a request for the current state changes nothing.
	 *
	 * @param enabled whether plan mode should be on
	 * @returns once the mode and its tool set are applied
	 */
	async setEnabled(enabled: boolean): Promise<void> {
		if (enabled) await this.#enter();
		else await this.#exit();
	}

	/**
	 * Turns plan mode on with the plan tool set, installs the proposal handler and journals the change.
	 * shortcut: keeps the session's model instead of switching to the `plan` model role as the TUI and ACP do; add the switch (and its restore on reopen) when RPC hosts need it.
	 *
	 * @param journaled the entry already in the journal, when restoring it
	 */
	async #enter(journaled?: { planFilePath: string }): Promise<void> {
		const session = this.#session;
		// A reset bumps the epoch; a session switch changes the transcript before its reconciler runs that reset.
		// Both are read before any await, so an entry asked for on one transcript never lands on the next.
		const epoch = this.#epoch;
		const sessionId = session.sessionManager.getSessionId();
		const superseded = () => epoch !== this.#epoch || session.sessionManager.getSessionId() !== sessionId;
		// An exit still restoring tools would hand this entry the plan tool set as its snapshot; its failure is the exit's to report.
		await this.#restoring?.catch(() => {});
		if (superseded()) return;
		const previous = session.getPlanModeState();
		if (previous?.enabled) return;

		const planFilePath = journaled?.planFilePath ?? previous?.planFilePath ?? DEFAULT_PLAN_FILE_URL;
		// Saved before the switch: a reset during it queues its restore behind the switch on the tool registry.
		const presentation: ToolPresentation = { ...snapshotPlanTools(session), sessionId };
		this.#previousTools = presentation;
		this.#announce(true); // before the mode is on: nothing may run in between that the host would still allow
		try {
			await enterPlanTools(
				session,
				{
					enabled: true,
					planFilePath,
					workflow: previous?.workflow ?? "parallel",
					reentry: previous !== undefined,
				},
				presentation,
			);
		} catch (error) {
			if (epoch === this.#epoch) this.#previousTools = undefined;
			this.#announce(session.getPlanModeState()?.enabled === true);
			throw error;
		}
		// A reset or session switch during an await owns leaving plan mode; nothing may land in the new transcript.
		if (superseded()) return;
		session.setPlanProposalHandler(this.#onProposal);
		if (session.isStreaming) {
			await session.sendPlanModeContext({ deliverAs: "steer" });
			if (superseded()) return;
		}
		if (!journaled) session.sessionManager.appendModeChange("plan", { planFilePath });
	}

	/**
	 * Turns plan mode off, restores the prior tool set and journals the change.
	 *
	 * @param approvedPlanFilePath the plan approved on the way out, if any
	 */
	async #exit(approvedPlanFilePath?: string): Promise<void> {
		const wasPlanning = this.#session.getPlanModeState()?.enabled === true;
		const sessionId = this.#session.sessionManager.getSessionId();
		const left = await this.#reset();
		// A session switch during the restore moved to a transcript this exit does not belong to.
		if (this.#session.sessionManager.getSessionId() !== sessionId) return;
		if (left && wasPlanning) {
			this.#session.sessionManager.appendModeChange(
				"none",
				approvedPlanFilePath ? { approvedPlanFilePath } : undefined,
			);
		}
	}

	/**
	 * Leaves the plan mode this controller entered, without journaling: closes an open approval and restores the prior tool set.
	 *
	 * @returns whether there was such plan mode to leave
	 */
	async #reset(): Promise<boolean> {
		const session = this.#session;
		const previous = this.#previousTools;
		this.#epoch++;
		// Plan mode this controller did not enter (`--plan-yolo`) belongs to its owner, which restores its own tools.
		if (!previous) return false;
		const state = session.getPlanModeState();
		this.#review?.abort();
		session.setPlanProposalHandler(null);

		// This exit owns the snapshot from here on, so an entry after it saves its own and keeps it.
		this.#previousTools = undefined;
		// A failed restore keeps plan state and its tools, so leaving can be retried.
		// Entries wait for the restore to settle, so none can have replaced the state meanwhile.
		const restoring = leavePlanTools(session, previous);
		this.#restoring = restoring;
		try {
			await restoring;
			this.#announce(false);
			return true;
		} catch (error) {
			const sessionId = session.sessionManager.getSessionId();
			if (sessionId !== previous.sessionId) {
				// After a session switch the new transcript starts its own plan mode on its own plan file, and journals it.
				session.setPlanModeState({
					enabled: true,
					planFilePath: DEFAULT_PLAN_FILE_URL,
					workflow: state?.workflow ?? "parallel",
					reentry: false,
				});
				session.sessionManager.appendModeChange("plan", { planFilePath: DEFAULT_PLAN_FILE_URL });
			}
			this.#previousTools = { ...previous, sessionId };
			session.setPlanProposalHandler(this.#onProposal);
			throw error;
		} finally {
			if (this.#restoring === restoring) this.#restoring = undefined;
		}
	}

	/** Records the exit of a transcript whose journal ends in plan mode, which this controller does not restore. */
	#leaveJournaledPlanMode(): void {
		if (this.#lastModeChange()?.mode === "plan") this.#session.sessionManager.appendModeChange("none");
	}

	#lastModeChange(): ModeChangeEntry | undefined {
		return this.#session.sessionManager.getBranch().findLast(entry => entry.type === "mode_change");
	}

	/**
	 * Asks the host to approve a proposed plan and applies the answer.
	 *
	 * @param title the title the agent passed to `propose`
	 * @param signal aborts with the proposing tool call
	 * @returns the `propose` result the agent reads
	 */
	async #handleProposal(title: string, signal?: AbortSignal): Promise<AgentToolResult<PlanApprovalDetails>> {
		const session = this.#session;
		const state = session.getPlanModeState();
		if (!state?.enabled) throw new ToolError("Plan mode is not active.");
		// Leaving bumps the epoch at once but keeps the state until its tools are gone; re-entering replaces the state.
		const epoch = this.#epoch;
		const ended = () => this.#epoch !== epoch || session.getPlanModeState() !== state;
		// Planning goes on only in a plan mode entered again since this proposal.
		const replanning = () => {
			const current = session.getPlanModeState();
			return current !== state && current?.enabled === true;
		};

		// Find the plan the agent wrote.
		const planFileOptions = {
			localProtocolOptions: {
				getArtifactsDir: () => session.sessionManager.getArtifactsDir(),
				getSessionId: () => session.sessionManager.getSessionId(),
			},
			cwd: session.sessionManager.getCwd(),
		};
		const {
			planFilePath,
			planContent,
			title: resolvedTitle,
		} = await resolveApprovedPlan({
			suppliedTitle: title,
			statePlanFilePath: state.planFilePath,
			readPlan: url => readPlanFile(url, planFileOptions),
			listPlanFiles: () => listPlanFiles(planFileOptions),
		});
		const details: PlanApprovalDetails = { planFilePath, title: resolvedTitle, planExists: true };
		const notApproved = (stillPlanning: boolean, feedback?: string): AgentToolResult<PlanApprovalDetails> => ({
			content: [
				{
					type: "text",
					text: prompt.render(rpcPlanNotApprovedPrompt, {
						stillPlanning,
						feedback,
						title: normalizePlanTitle(resolvedTitle).title,
					}),
				},
			],
			details,
		});

		// Plan mode may have ended while the plan was read: no approval for a review that no longer applies.
		if (ended()) return notApproved(replanning());

		// The approval previews the plan's first lines and closes when the tool call aborts (Stop) or plan mode ends.
		const lines = planContent.split("\n");
		const preview = lines.slice(0, PREVIEW_LINES).join("\n") + (lines.length > PREVIEW_LINES ? "\n…" : "");
		const planBytes = Buffer.byteLength(planContent, "utf8");
		if (this.#host && planBytes > HOST_PLAN_MAX_BYTES) {
			return notApproved(
				true,
				`it is ${planBytes} bytes, and a plan that cannot be shown whole (up to ${HOST_PLAN_MAX_BYTES} bytes) is never put up for approval. Shorten the plan file (drop detail the implementer can find in the code).`,
			);
		}
		const review = new AbortController();
		this.#review = review;
		const reviewSignal = signal ? AbortSignal.any([signal, review.signal]) : review.signal;
		let choice: string | undefined;
		let feedback: string | undefined;
		try {
			if (this.#host) {
				const verdict = await this.#host.approve(resolvedTitle, planContent, reviewSignal);
				if (verdict.approved) choice = RPC_PLAN_APPROVE_OPTION;
				else feedback = verdict.feedback;
			} else {
				choice = await this.#requestApproval(
					{
						title: `Approve plan "${resolvedTitle}" and start implementation?\n\n${preview}`,
						options: [RPC_PLAN_APPROVE_OPTION, RPC_PLAN_REFINE_OPTION],
						planFilePath: resolvePlanFilePath(planFilePath, planFileOptions),
					},
					reviewSignal,
				);
			}
		} finally {
			if (this.#review === review) this.#review = undefined;
		}

		// An answer applies only to the plan mode it was asked in: leaving and re-entering replaces the state.
		if (ended()) return notApproved(replanning());
		if (choice === RPC_PLAN_APPROVE_OPTION) {
			// The host may have edited the plan before approving: the agent executes the file as it is now.
			const approvedContent = (await readPlanFile(planFilePath, planFileOptions)) ?? planContent;
			// Plan mode may have ended or the call stopped during the read: the approval no longer applies.
			if (ended() || signal?.aborted) return notApproved(ended() ? replanning() : true);
			// Foundry's human approved the text they read, not whatever is in the file since.
			if (this.#host && approvedContent !== planContent) {
				return notApproved(
					true,
					"the plan file changed while it was being reviewed. Call `propose` again with the plan as it is now.",
				);
			}
			session.setPlanReferencePath(planFilePath);
			await this.#exit(planFilePath);
			session.markPlanReferenceSent();
			if (!this.#host) {
				await autosaveApprovedPlan({
					settings: session.settings,
					cwd: session.sessionManager.getCwd(),
					title: resolvedTitle,
					planContent: approvedContent,
				}).catch(error => logger.warn("Failed to autosave approved plan", { error }));
			}
			const text = prompt.render(planModeApprovedPrompt, {
				planFilePath,
				planContent: approvedContent,
				contextPreserved: true,
				tools: session.getEnabledToolNames(),
			});
			return { content: [{ type: "text", text }], details };
		}

		// Anything else keeps planning on the plan just reviewed, and the agent waits for the user's feedback.
		if (state.planFilePath !== planFilePath) {
			session.setPlanModeState({ ...state, planFilePath });
			session.sessionManager.appendModeChange("plan", { planFilePath });
		}
		// Feedback given with the answer is worked on at once; without it the user writes next.
		if (!feedback) session.awaitUserBeforePlanDecision();
		return notApproved(true, feedback);
	}
}
