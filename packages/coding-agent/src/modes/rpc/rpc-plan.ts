/**
 * Plan mode for RPC hosts (`--mode rpc` and `--mode rpc-ui`). Foundry patch (integrations/omp-runtime-foundry).
 *
 * `/plan` is a TUI handler: it has no RPC command (ACP has a mode switch), so a host that drives the child over RPC could never enter the
 * mode (the text went to the model as a plain prompt). This controller does what `InteractiveMode.#enterPlanMode` and the ACP mode switch do,
 * on the shared session state: the read-only guard of the write/edit tools, the plan-mode system message and the `propose` approval path all
 * hang off `session.setPlanModeState` and `session.setPlanProposalHandler`, so they apply unchanged.
 *
 * Approval is the host's: the proposal handler asks the human through the RPC `ask` dialog (an approve/refine choice with the plan as the
 * preview and a free-text field for what to change) and falls back to a `select` dialog for a host that did not opt in with `set_ask_dialog`.
 * Anything but an explicit approval keeps plan mode on, so closing the dialog can never grant write access.
 */
import type { AgentToolResult } from "@oh-my-pi/pi-agent-core";
import { logger } from "@oh-my-pi/pi-utils";
import type { ExtensionAskDialogQuestion, ExtensionAskDialogResult } from "../../extensibility/extensions/types";
import { normalizePlanTitle, type PlanApprovalDetails, resolveApprovedPlan } from "../../plan-mode/approved-plan";
import { autosaveApprovedPlan } from "../../plan-mode/plan-autosave";
import { listPlanFiles, readPlanFile } from "../../plan-mode/plan-files";
import { cfgPlanEnabled } from "../../plan-mode/settings";
import type { AgentSession } from "../../session/agent-session";
import { isMCPToolName } from "../../tools/builtin-names";
import { ToolError } from "../../tools/tool-errors";

const DEFAULT_PLAN_FILE_URL = "local://PLAN.md";
export const PLAN_APPROVE_OPTION = "Approve and start implementing";
export const PLAN_REFINE_OPTION = "Keep planning";
/**
 * The most plan text (UTF-8 bytes) the human is shown whole. The host caps a preview at 4096 bytes and would cut a longer one; a plan that cannot
 * be shown whole is never put up for approval (approval ends plan mode), the agent is told to shorten it instead.
 */
const PLAN_PREVIEW_MAX_BYTES = 3500;

export type RpcPlanOp = "get" | "enter" | "exit";

export interface RpcPlanCommand {
	op: RpcPlanOp;
}

export interface RpcPlanResult {
	enabled: boolean;
	planFilePath: string | null;
}

/** Asks the human something; undefined when the dialog was cancelled. Provided by rpc-mode (it owns the pending-request table). */
export interface RpcPlanDialogs {
	ask(questions: ExtensionAskDialogQuestion[]): Promise<ExtensionAskDialogResult | undefined>;
	select(title: string, options: string[]): Promise<string | undefined>;
	askEnabled(): boolean;
	/** Plan mode turned on or off. Reaches the host as its own top-level frame (not a UI notify: nothing the agent can make the runtime print
	 *  looks like it), so the host can refuse everything that is not read-only while the mode is on. */
	stateChanged(enabled: boolean): void;
}

/** The tool presentation before plan mode touched it, restored when the mode ends (MCP tools keep whatever selection is current). */
interface ToolPresentation {
	enabled: string[];
	mounted: string[];
	registered: string[];
}

export class RpcPlanController {
	readonly #session: AgentSession;
	readonly #dialogs: RpcPlanDialogs;
	#previous: ToolPresentation | undefined;
	/** A plan file was entered once already: the next entry tells the model it is a re-entry. */
	#hasEntered = false;

	constructor(session: AgentSession, dialogs: RpcPlanDialogs) {
		this.#session = session;
		this.#dialogs = dialogs;
	}

	get enabled(): boolean {
		return this.#session.getPlanModeState()?.enabled === true;
	}

	async handle(command: RpcPlanCommand): Promise<RpcPlanResult> {
		switch (command.op) {
			case "get":
				return this.#result();
			case "enter":
				await this.#enter();
				return this.#result();
			case "exit":
				await this.#exit();
				return this.#result();
			default:
				throw new Error("Unknown plan op");
		}
	}

	/** Re-enter plan mode recorded in the session file (a resumed or restarted session); clear a stale entry when plan mode is off in settings. */
	async reconcile(): Promise<void> {
		const context = this.#session.sessionManager.buildSessionContext();
		if (context.mode !== "plan") return;
		if (!cfgPlanEnabled.get(this.#session.settings)) {
			this.#session.sessionManager.appendModeChange("none");
			return;
		}
		const planFilePath =
			typeof context.modeData?.planFilePath === "string" ? context.modeData.planFilePath : undefined;
		await this.#enter({ planFilePath, persist: false });
	}

	/** The session file changed under the live session (new, switch, open, fork): plan mode belongs to the session that set it. */
	async sessionChanged(): Promise<void> {
		await this.#clear();
		await this.reconcile();
	}

	#result(): RpcPlanResult {
		const state = this.#session.getPlanModeState();
		return { enabled: state?.enabled === true, planFilePath: state?.enabled ? state.planFilePath : null };
	}

	async #enter(options?: { planFilePath?: string; persist?: boolean }): Promise<void> {
		if (this.enabled) return;
		const session = this.#session;
		if (!cfgPlanEnabled.get(session.settings)) {
			throw new Error("Plan mode is disabled. Enable it in settings (plan.enabled).");
		}
		if (session.getGoalModeState()) {
			throw new Error("Exit goal mode first.");
		}
		// Plan mode ends by `propose`, which a --no-tools session does not register.
		if (session.restrictToolNames) {
			throw new Error("Plan mode is unavailable in a --no-tools session.");
		}
		const planFilePath = options?.planFilePath ?? (session.getPlanReferencePath() || DEFAULT_PLAN_FILE_URL);
		const previousTools = session.getEnabledToolNames();
		const previousMounted = session.getMountedToolCommandNames();
		// The agent drafts the plan with `write` and submits it with `propose`, so `write` must be active: the built-in one only, because an
		// extension's `write` would break plan mode's read-only guard.
		const tools = [
			...new Set([
				...previousTools.filter(name => name !== "write"),
				...(session.hasBuiltInTool("write") ? ["write"] : []),
			]),
		];
		const previousState = session.getPlanModeState();
		session.setPlanModeState({ enabled: true, planFilePath, workflow: "parallel", reentry: this.#hasEntered });
		this.#dialogs.stateChanged(true); // before anything else can run: from here the host refuses what is not read-only
		try {
			await session.setActiveToolsByName(tools);
		} catch (error) {
			session.setPlanModeState(previousState);
			this.#dialogs.stateChanged(previousState?.enabled === true);
			throw error;
		}
		this.#previous = {
			enabled: previousTools.filter(name => !isMCPToolName(name)),
			mounted: previousMounted.filter(name => !isMCPToolName(name)),
			registered: session.getAllToolNames(),
		};
		session.setPlanProposalHandler?.(title => this.#propose(title));
		if (session.isStreaming) {
			await session.sendPlanModeContext({ deliverAs: "steer" });
		}
		this.#hasEntered = true;
		if (options?.persist !== false) session.sessionManager.appendModeChange("plan", { planFilePath });
	}

	async #exit(): Promise<void> {
		if (!this.enabled) return;
		await this.#clear();
		this.#hasEntered = false;
		this.#session.sessionManager.appendModeChange("none");
	}

	/** Leaves plan mode without touching the session file. */
	async #clear(): Promise<void> {
		if (!this.enabled) return;
		this.#session.setPlanProposalHandler?.(null);
		this.#session.setPlanModeState(undefined);
		this.#dialogs.stateChanged(false);
		const previous = this.#previous;
		this.#previous = undefined;
		if (previous) {
			try {
				await this.#session.restoreNonMCPToolPresentation(previous.enabled, previous.mounted, previous.registered);
			} catch (error) {
				logger.warn("Failed to restore the tool presentation after plan mode", { error: String(error) });
			}
		}
	}

	/** The `propose` handler: validate the plan file, ask the human, and on approval leave plan mode so the agent regains its tools. */
	async #propose(title: string): Promise<AgentToolResult<unknown>> {
		const session = this.#session;
		const state = session.getPlanModeState();
		if (!state?.enabled) throw new ToolError("Plan mode is not active.");
		const options = {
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
			readPlan: url => readPlanFile(url, options),
			listPlanFiles: () => listPlanFiles(options),
		});
		const planBytes = Buffer.byteLength(planContent, "utf8");
		const verdict =
			planBytes > PLAN_PREVIEW_MAX_BYTES
				? {
						approved: false,
						feedback: `The plan is ${planBytes} bytes; the human can only review up to ${PLAN_PREVIEW_MAX_BYTES} bytes of it in one piece and approval is refused for a plan that cannot be shown whole. Shorten the plan file (drop detail the implementer can find in the code) and propose it again.`,
					}
				: await this.#askApproval(resolvedTitle, planContent);
		const details: PlanApprovalDetails = { planFilePath, title: resolvedTitle, planExists: true };
		if (!verdict.approved) {
			// Refinement keeps plan mode on; the reviewed path becomes the plan path so the next turn targets the plan just reviewed.
			// Re-read the state: an exit during the awaited dialog cleared it, and writing back the stale snapshot would re-enable plan mode.
			const current = session.getPlanModeState();
			if (current?.enabled && current.planFilePath !== planFilePath) {
				session.setPlanModeState({ ...current, planFilePath });
				session.sessionManager.appendModeChange("plan", { planFilePath });
			}
			const normalizedTitle = normalizePlanTitle(resolvedTitle).title;
			const feedback = verdict.feedback ? ` The human asked for: ${verdict.feedback}` : "";
			return {
				content: [
					{
						type: "text" as const,
						text: `Plan refinement requested.${feedback} Update the plan file, then call propose with ${normalizedTitle} again when ready.`,
					},
				],
				details,
			};
		}
		session.setPlanReferencePath(planFilePath);
		await this.#clear();
		// A recorded approval is what lets a later prompt of this session reference the plan file as the plan to execute.
		session.sessionManager.appendModeChange("none", { approvedPlanFilePath: planFilePath });
		try {
			await autosaveApprovedPlan({
				settings: session.settings,
				cwd: session.sessionManager.getCwd(),
				title: resolvedTitle,
				planContent,
			});
		} catch (error) {
			logger.warn("Failed to autosave approved plan", { error: String(error) });
		}
		return {
			content: [
				{
					type: "text" as const,
					text: `Plan approved at ${planFilePath}. Plan mode exited; proceed with the implementation.`,
				},
			],
			details,
		};
	}

	async #askApproval(title: string, planContent: string): Promise<{ approved: boolean; feedback?: string }> {
		const preview = planContent; // whole: #propose refuses a plan over PLAN_PREVIEW_MAX_BYTES before asking
		if (this.#dialogs.askEnabled()) {
			const question: ExtensionAskDialogQuestion = {
				id: "plan",
				header: "Plan approval",
				question: `Approve the plan "${title}" and let the agent start implementing? Choose "${PLAN_REFINE_OPTION}", or type what to change, to keep planning.`,
				options: [
					{ label: PLAN_APPROVE_OPTION, description: "Plan mode ends and the agent gets its tools back", preview },
					{ label: PLAN_REFINE_OPTION, description: "Plan mode stays on; the agent revises the plan" },
				],
				recommended: 0,
			};
			const result = await this.#dialogs.ask([question]);
			if (!result || result.kind !== "submit") return { approved: false };
			const answer = result.results[0];
			if (answer?.timedOut) return { approved: false };
			const approved = answer?.selectedOptions.length === 1 && answer.selectedOptions[0] === PLAN_APPROVE_OPTION;
			return { approved, feedback: approved ? undefined : answer?.customInput };
		}
		const value = await this.#dialogs.select(`Approve the plan "${title}"?\n\n${preview}`, [
			PLAN_APPROVE_OPTION,
			PLAN_REFINE_OPTION,
		]);
		return { approved: value === PLAN_APPROVE_OPTION };
	}
}
