/**
 * How a human approves a plan over RPC in Foundry (integrations/omp-runtime-foundry): the whole plan as the preview of an `ask` dialog with a
 * free-text field for what to change, or a `select` for a host that did not opt in with `set_ask_dialog`. Anything but an explicit approval
 * keeps plan mode on, so closing the dialog can never grant write access.
 */
import type { ExtensionAskDialogQuestion, ExtensionAskDialogResult } from "../../extensibility/extensions/types";

export const PLAN_APPROVE_OPTION = "Approve and start implementing";
export const PLAN_REFINE_OPTION = "Keep planning";

/** The dialogs a plan approval can use; each resolves `undefined` when it was cancelled. */
export interface PlanApprovalDialogs {
	ask?(questions: ExtensionAskDialogQuestion[]): Promise<ExtensionAskDialogResult | undefined>;
	select(title: string, options: string[]): Promise<string | undefined>;
}

/**
 * Asks the human to approve a plan.
 *
 * @returns whether they did, and what they asked to change when they typed something instead
 */
export async function askPlanApproval(
	title: string,
	plan: string,
	dialogs: PlanApprovalDialogs,
): Promise<{ approved: boolean; feedback?: string }> {
	if (!dialogs.ask) {
		const choice = await dialogs.select(`Approve the plan "${title}"?\n\n${plan}`, [
			PLAN_APPROVE_OPTION,
			PLAN_REFINE_OPTION,
		]);
		return { approved: choice === PLAN_APPROVE_OPTION };
	}
	const result = await dialogs.ask([
		{
			id: "plan",
			header: "Plan approval",
			question: `Approve the plan "${title}" and let the agent start implementing? Choose "${PLAN_REFINE_OPTION}", or type what to change, to keep planning.`,
			options: [
				{
					label: PLAN_APPROVE_OPTION,
					description: "Plan mode ends and the agent gets its tools back",
					preview: plan,
				},
				{ label: PLAN_REFINE_OPTION, description: "Plan mode stays on; the agent revises the plan" },
			],
			recommended: 0,
		},
	]);
	if (result?.kind !== "submit") return { approved: false };
	const answer = result.results[0];
	if (!answer || answer.timedOut) return { approved: false };
	const approved = answer.selectedOptions.length === 1 && answer.selectedOptions[0] === PLAN_APPROVE_OPTION;
	return { approved, feedback: approved ? undefined : answer.customInput };
}
