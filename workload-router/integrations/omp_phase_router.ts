/**
 * Oh My Pi (OMP) phase-router signal adapter.
 *
 * OpenCode loads the opencode-phase-router plugin through chat.headers.
 * OMP has no chat.headers hook, so this extension mirrors the same
 * classification, phase tracking and header vocabulary for the OMP client.
 *
 * The extension does not change model selection, tool approvals or the
 * request payload. It wraps the active model's request-header resolver
 * (Model.resolveHeaders) so each provider request reads the current tracker
 * state. Static provider/model headers stay in place.
 *
 * Usage:
 *   omp -e workload-router/integrations/omp_phase_router.ts ...
 *   or copy this file into ~/.omp/agent/extensions/.
 *
 * Environment:
 *   OMP_PHASE_ROUTER_PROVIDERS  comma list of provider names (default vps-gateway)
 *   OMP_PHASE_ROUTER_PHASE      optional phase override (also accepts OMP_PHASE)
 */

import { promises as fs } from "node:fs";
import path from "node:path";

export type Category =
	| "research"
	| "agentic_coding"
	| "coding_fix"
	| "web_search"
	| "problem_solving"
	| "simple_question"
	| "config_change"
	| "other";

export type Phase = "plan" | "build_exploration" | "build_iteration" | "build_verification";

export type SpecStrength = "none" | "light" | "standard" | "rigorous";

export interface Classification {
	category: Category;
	score: number;
	runnerUp: number;
	ambiguous: boolean;
}

export interface PhaseRoutingConfig {
	plan?: string;
	build_exploration?: string;
	build_iteration?: string;
	build_verification?: string;
}

export interface SpecStatus {
	exists: boolean;
	path?: string;
	ageMs?: number;
}

export interface PhaseTracker {
	sessionId: string;
	worktree: string;
	currentPhase: Phase;
	currentCategory: Category;
	lastClassification: Classification | undefined;
	specStrength: SpecStrength;
	consecutiveFailures: number;
	bouncedThisSession: boolean;
	routing: Required<PhaseRoutingConfig>;
	specStatus: SpecStatus;
}

interface ResolverState {
	sessionId: string;
	baseResolve?: (signal?: AbortSignal) => Promise<Record<string, string> | undefined>;
	baseHeaders?: Record<string, string>;
	wrapped: (signal?: AbortSignal) => Promise<Record<string, string> | undefined>;
}

interface Rule {
	category: Category;
	patterns: (string | RegExp)[];
}

const RULES: Rule[] = [
	{
		category: "web_search",
		patterns: [
			/\bsearch the web\b/i,
			/\bweb ?search\b/i,
			/\bgoogle\b/i,
			/\blook up\b/i,
			/\bfind (info|information|articles|docs|documentation) (about|on|for)\b/i,
			/\bsearch for\b/i,
			/\bbrowse\b/i,
		],
	},
	{
		category: "config_change",
		patterns: [
			/\bopencode\.json\b/i,
			/\bconfig(uration)? file\b/i,
			/\bconfigure\b/i,
			/\badd (a )?(file|plugin|provider|model|agent|command|package|dependency)\b/i,
			/\bremove (a )?(file|plugin|provider|model|agent|command|package|dependency)\b/i,
			/\bchange (the )?settings\b/i,
			/\bedit (the )?config\b/i,
			/\bset up (a )?(server|service|vps|systemd|docker|nginx)\b/i,
			/\bdeploy (to|a)\b/i,
		],
	},
	{
		category: "agentic_coding",
		patterns: [
			/\bimplement\b/i,
			/\bbuild a\b/i,
			/\bcreate a (feature|module|component|service|package|tool)\b/i,
			/\bdevelop\b/i,
			/\brefactor\b/i,
			/\badd (a )?feature\b/i,
			/\bnew (feature|module|component|service)\b/i,
			/\bfrom scratch\b/i,
			/\bscaffold\b/i,
			/\barchitect(ure)?\b/i,
		],
	},
	{
		category: "coding_fix",
		patterns: [
			/\bfix\b/i,
			/\bbug\b/i,
			/\berror\b/i,
			/\bbroken\b/i,
			/\bnot working\b/i,
			/\bfailing\b/i,
			/\bcrash\b/i,
			/\bdebug\b/i,
			/\bpatch\b/i,
			/\bresolve (the |an )?issue\b/i,
			/\bstack ?trace\b/i,
		],
	},
	{
		category: "research",
		patterns: [
			/\bresearch\b/i,
			/\binvestigate\b/i,
			/\blook into\b/i,
			/\bexplore\b/i,
			/\bstudy\b/i,
			/\bcompare\b/i,
			/\banalyze\b/i,
			/\bwhat are the (options|alternatives|trade-?offs)\b/i,
			/\bevaluate\b/i,
		],
	},
	{
		category: "problem_solving",
		patterns: [
			/\bhow (do|should|can) i\b/i,
			/\bhow to\b/i,
			/\bwhat'?s the best way\b/i,
			/\bshould i\b/i,
			/\bwhy (does|do|is|are)\b/i,
			/\bexplain\b/i,
			/\bunderstand\b/i,
			/\bhelp me (decide|choose|figure out)\b/i,
		],
	},
	{
		category: "simple_question",
		patterns: [/\bwhat is\b/i, /\bwho is\b/i, /\bwhen (is|was|did)\b/i, /\bwhere (is|are)\b/i, /\bsummarize\b/i, /\blist\b/i],
	},
];

export const AMBIGUITY_MARGIN = 1;
export const FAILURE_BOUNCE_THRESHOLD = 3;

const DEFAULT_ROUTING: Required<PhaseRoutingConfig> = {
	plan: "vps-gateway/agent-oracle",
	build_exploration: "vps-gateway/coding-elite",
	build_iteration: "vps-gateway/coding-fast",
	build_verification: "vps-gateway/coding-elite",
};

const SPEC_FILENAMES = ["SPEC.md", "spec.md", "SPEC.MD"];
const VALID_PHASES = new Set<Phase>(["plan", "build_exploration", "build_iteration", "build_verification"]);

const FAILURE_TOKENS = [
	"spec does not cover",
	"spec doesn't cover",
	"missing requirement",
	"i need to clarify",
	"stop and redesign",
	"not in scope",
];

const REDESIGN_PROMPT_MARKERS = ["stop and redesign", "let me reconsider", "change of approach", "rethink"];

const FRAGMENTS: Record<SpecStrength, string> = {
	none: "",
	light:
		"Apply light process: state the change briefly before acting, verify the result after. " +
		"No spec document or formal plan required.",
	standard:
		"Apply standard process: plan the implementation in steps before coding, write/run the " +
		"relevant tests after each non-trivial change, and stop to re-plan if a step reveals a " +
		"gap. Reference the SPEC.md sections you are satisfying.",
	rigorous:
		"Apply rigorous process: produce or update SPEC.md (Goal, Context, Acceptance Criteria, " +
		"Constraints, Scope, Verification) before any code. Write failing tests first (red), " +
		"implement to green, then refactor. On 3 consecutive build/test/lint failures or a " +
		"missing-requirement signal, stop and re-plan: rewrite the affected SPEC section before " +
		"continuing. No code ships without a matching SPEC section.",
};

function countMatches(text: string, patterns: (string | RegExp)[]): number {
	let score = 0;
	for (const pattern of patterns) {
		if (typeof pattern === "string") {
			if (text.toLowerCase().includes(pattern.toLowerCase())) score += 1;
		} else {
			const matches = text.match(new RegExp(pattern.source, pattern.flags + "g"));
			if (matches) score += matches.length;
		}
	}
	return score;
}

export function classifyText(text: string): Classification {
	if (!text || !text.trim()) {
		return { category: "other", score: 0, runnerUp: 0, ambiguous: false };
	}
	const scored = RULES.map((rule) => ({
		category: rule.category,
		score: countMatches(text, rule.patterns),
	})).sort((a, b) => b.score - a.score);
	const top = scored[0];
	const second = scored[1];
	if (!top || top.score === 0) {
		return { category: "other", score: 0, runnerUp: 0, ambiguous: false };
	}
	const runnerUp = second?.score ?? 0;
	return {
		category: top.category,
		score: top.score,
		runnerUp,
		ambiguous: top.score - runnerUp < AMBIGUITY_MARGIN,
	};
}

export function defaultRouting(): Required<PhaseRoutingConfig> {
	return { ...DEFAULT_ROUTING };
}

export function resolveRoutingModel(
	phase: Phase,
	config: PhaseRoutingConfig = DEFAULT_ROUTING,
): string {
	return config[phase] ?? DEFAULT_ROUTING[phase];
}

export function categoryToPhase(category: Category): Phase {
	switch (category) {
		case "agentic_coding":
			return "build_exploration";
		case "coding_fix":
			return "build_iteration";
		case "config_change":
			return "build_iteration";
		default:
			return "plan";
	}
}

export function pickInitialPhase(spec: SpecStatus): Phase {
	if (!spec.exists) return "plan";
	if (spec.ageMs !== undefined && spec.ageMs > 7 * 24 * 3600 * 1000) return "plan";
	return "build_exploration";
}

export function shouldBounceToPlan(state: Pick<PhaseTracker, "consecutiveFailures" | "bouncedThisSession">): boolean {
	if (state.bouncedThisSession) return false;
	return state.consecutiveFailures >= FAILURE_BOUNCE_THRESHOLD;
}

export function looksLikeFailure(title: string, output: string): boolean {
	const lower = `${title}\n${output}`.toLowerCase();
	return FAILURE_TOKENS.some((token) => lower.includes(token));
}

export function userAskedForRedesign(message: string): boolean {
	const lower = message.toLowerCase();
	return REDESIGN_PROMPT_MARKERS.some((marker) => lower.includes(marker));
}

export function decideStrength(input: {
	category: Category;
	phase: Phase;
	consecutiveFailures: number;
	bouncedThisSession: boolean;
}): SpecStrength {
	const { category, phase, consecutiveFailures, bouncedThisSession } = input;
	if (category === "simple_question" || category === "other") return "none";
	if (category === "web_search") return "light";
	if (category === "problem_solving") return "light";
	if (category === "config_change") return "light";
	if (category === "coding_fix") return "light";
	if (category === "research") return phase === "plan" ? "standard" : "light";
	if (phase === "plan") return "rigorous";
	if (bouncedThisSession) return "rigorous";
	if (consecutiveFailures >= 2) return "rigorous";
	return "standard";
}

export function strengthSystemFragment(strength: SpecStrength): string {
	return FRAGMENTS[strength] ?? "";
}

export async function detectSpec(worktree: string): Promise<SpecStatus> {
	for (const name of SPEC_FILENAMES) {
		const candidate = path.join(worktree, name);
		try {
			const stat = await fs.stat(candidate);
			return {
				exists: true,
				path: candidate,
				ageMs: Date.now() - stat.mtimeMs,
			};
		} catch {
			// Try the next filename.
		}
	}
	return { exists: false };
}

export function createPhaseTracker(
	sessionId: string,
	worktree: string,
	routing?: PhaseRoutingConfig,
): PhaseTracker {
	return {
		sessionId,
		worktree,
		currentPhase: "plan",
		currentCategory: "other",
		lastClassification: undefined,
		specStrength: "none",
		consecutiveFailures: 0,
		bouncedThisSession: false,
		routing: { ...defaultRouting(), ...(routing ?? {}) },
		specStatus: { exists: false },
	};
}

export function recomputeStrength(tracker: PhaseTracker): void {
	tracker.specStrength = decideStrength({
		category: tracker.currentCategory,
		phase: tracker.currentPhase,
		consecutiveFailures: tracker.consecutiveFailures,
		bouncedThisSession: tracker.bouncedThisSession,
	});
}

export function applyClassification(tracker: PhaseTracker, text: string): Classification {
	const classification = classifyText(text);
	tracker.lastClassification = classification;
	tracker.currentCategory = classification.category;
	const redesign = userAskedForRedesign(text);
	if (redesign && tracker.currentPhase !== "plan") {
		tracker.currentPhase = "plan";
		tracker.consecutiveFailures = 0;
	} else if (tracker.specStatus.exists && !redesign) {
		const mapped = categoryToPhase(classification.category);
		if (mapped !== tracker.currentPhase && mapped !== "plan") {
			tracker.currentPhase = mapped;
		}
	}
	recomputeStrength(tracker);
	return classification;
}

export function composePhaseStateLine(tracker: PhaseTracker): string {
	const routingModel = resolveRoutingModel(tracker.currentPhase, tracker.routing);
	return (
		`phase-router state: phase=${tracker.currentPhase} ` +
		`category=${tracker.currentCategory} ` +
		`spec_strength=${tracker.specStrength} ` +
		`routing_model=${routingModel} ` +
		`consecutive_failures=${tracker.consecutiveFailures} ` +
		`bounced=${tracker.bouncedThisSession ? 1 : 0}. ` +
		"Continue routing prompts using this state until the next user message re-classifies."
	);
}

function cleanHeaderValue(value: string): string {
	return value.replace(/[\r\n]/g, "").slice(0, 256);
}

function envPhaseOverride(): Phase | undefined {
	const raw = (process.env.OMP_PHASE_ROUTER_PHASE ?? process.env.OMP_PHASE ?? "").trim();
	return VALID_PHASES.has(raw as Phase) ? (raw as Phase) : undefined;
}

export function buildSignalHeaders(tracker: PhaseTracker): Record<string, string> {
	const phase = envPhaseOverride() ?? tracker.currentPhase;
	const routingModel = resolveRoutingModel(tracker.currentPhase, tracker.routing);
	const headers: Record<string, string> = {
		"X-Session-Id": cleanHeaderValue(tracker.sessionId),
		"X-Phase-Router-Phase": phase,
		"X-Phase-Router-Category": tracker.currentCategory,
		"X-Phase-Router-Spec-Strength": tracker.specStrength,
		"X-Phase-Router-Routing-Model": routingModel,
	};
	if (tracker.lastClassification) {
		headers["X-Phase-Router-Score"] = String(tracker.lastClassification.score);
		headers["X-Phase-Router-RunnerUp"] = String(tracker.lastClassification.runnerUp);
		headers["X-Phase-Router-Ambiguous"] = tracker.lastClassification.ambiguous ? "1" : "0";
	}
	return headers;
}

function targetProviders(): Set<string> {
	const raw = process.env.OMP_PHASE_ROUTER_PROVIDERS ?? "vps-gateway";
	return new Set(
		raw
			.split(",")
			.map((name) => name.trim())
			.filter(Boolean),
	);
}

function extractToolResultText(event: { content?: unknown }): string {
	const content = event?.content;
	if (!Array.isArray(content)) return "";
	const texts: string[] = [];
	for (const part of content) {
		if (part && typeof part === "object") {
			const candidate = part as { type?: unknown; text?: unknown };
			if (candidate.type === "text" && typeof candidate.text === "string") texts.push(candidate.text);
		}
	}
	return texts.join("\n");
}

/**
 * OMP extension factory. `pi` is typed as `any` on purpose so this standalone
 * file loads from a repo path without resolving the OMP package.
 */
export default function ompPhaseRouter(pi: any): void {
	const trackers = new Map<string, PhaseTracker>();
	const resolvers = new WeakMap<object, ResolverState>();
	const providers = targetProviders();

	const sessionIdOf = (ctx: any): string => {
		try {
			const id = ctx?.sessionManager?.getSessionId?.();
			if (typeof id === "string" && id) return id;
		} catch {
			// Fall through to a stable per-process fallback.
		}
		return "omp-session";
	};

	const worktreeOf = (ctx: any): string => {
		return typeof ctx?.cwd === "string" && ctx.cwd ? ctx.cwd : process.cwd();
	};

	const getOrCreateTracker = (sessionId: string, worktree: string): PhaseTracker => {
		let tracker = trackers.get(sessionId);
		if (!tracker) {
			tracker = createPhaseTracker(sessionId, worktree);
			trackers.set(sessionId, tracker);
		}
		return tracker;
	};

	const installResolver = (model: any, tracker: PhaseTracker): void => {
		if (!model || typeof model !== "object" || !providers.has(model.provider)) return;
		const existing = resolvers.get(model);
		if (existing && existing.sessionId === tracker.sessionId && model.resolveHeaders === existing.wrapped) {
			return;
		}
		const baseResolve = existing
			? existing.baseResolve
			: typeof model.resolveHeaders === "function"
				? (model.resolveHeaders as (signal?: AbortSignal) => Promise<Record<string, string> | undefined>)
				: undefined;
		const baseHeaders = existing
			? existing.baseHeaders
			: model.headers && typeof model.headers === "object"
				? { ...(model.headers as Record<string, string>) }
				: undefined;
		const wrapped = async (signal?: AbortSignal): Promise<Record<string, string> | undefined> => {
			signal?.throwIfAborted();
			let merged: Record<string, string> = {};
			if (baseResolve) {
				const resolved = await baseResolve.call(model, signal);
				if (resolved) merged = { ...resolved };
			} else if (baseHeaders) {
				merged = { ...baseHeaders };
			}
			Object.assign(merged, buildSignalHeaders(tracker));
			return merged;
		};
		try {
			model.resolveHeaders = wrapped;
			resolvers.set(model, { sessionId: tracker.sessionId, baseResolve, baseHeaders, wrapped });
		} catch {
			// A frozen model cannot be wrapped; never break the provider request.
		}
	};

	const trackerFor = (ctx: any): PhaseTracker | undefined => {
		const sessionId = sessionIdOf(ctx);
		return trackers.get(sessionId);
	};

	pi.on("session_start", async (_event: any, ctx: any) => {
		const sessionId = sessionIdOf(ctx);
		const worktree = worktreeOf(ctx);
		const spec = await detectSpec(worktree);
		const created = !trackers.has(sessionId);
		const tracker = getOrCreateTracker(sessionId, worktree);
		tracker.specStatus = spec;
		if (created) {
			tracker.currentPhase = pickInitialPhase(spec);
			tracker.consecutiveFailures = 0;
			tracker.bouncedThisSession = false;
			recomputeStrength(tracker);
		}
		installResolver(ctx?.model, tracker);
	});

	pi.on("before_agent_start", async (event: any, ctx: any) => {
		const sessionId = sessionIdOf(ctx);
		const worktree = worktreeOf(ctx);
		const spec = await detectSpec(worktree);
		const created = !trackers.has(sessionId);
		const tracker = getOrCreateTracker(sessionId, worktree);
		tracker.specStatus = spec;
		if (created) {
			tracker.currentPhase = pickInitialPhase(spec);
			tracker.consecutiveFailures = 0;
			tracker.bouncedThisSession = false;
			recomputeStrength(tracker);
		}
		if (event?.reason !== "revive" && typeof event?.prompt === "string" && event.prompt.trim()) {
			applyClassification(tracker, event.prompt);
		} else {
			recomputeStrength(tracker);
		}
		installResolver(ctx?.model, tracker);
		return undefined;
	});

	pi.on("tool_result", async (event: any, ctx: any) => {
		const tracker = trackerFor(ctx);
		if (!tracker || tracker.currentPhase === "plan") return undefined;
		const text = extractToolResultText(event);
		const failure = Boolean(event?.isError) || looksLikeFailure(String(event?.toolName ?? ""), text);
		if (failure) {
			tracker.consecutiveFailures += 1;
			recomputeStrength(tracker);
			if (shouldBounceToPlan(tracker)) {
				tracker.currentPhase = "plan";
				tracker.consecutiveFailures = 0;
				tracker.bouncedThisSession = true;
				recomputeStrength(tracker);
			}
		} else if (tracker.currentPhase === "build_exploration") {
			tracker.consecutiveFailures = 0;
			tracker.currentPhase = "build_iteration";
			recomputeStrength(tracker);
		}
		installResolver(ctx?.model, tracker);
		return undefined;
	});

	pi.on("session.compacting", async (event: any, ctx: any) => {
		const sessionId = typeof event?.sessionId === "string" && event.sessionId ? event.sessionId : sessionIdOf(ctx);
		let tracker = trackers.get(sessionId);
		if (!tracker) {
			const worktree = worktreeOf(ctx);
			const spec = await detectSpec(worktree);
			tracker = createPhaseTracker(sessionId, worktree);
			tracker.specStatus = spec;
			tracker.currentPhase = pickInitialPhase(spec);
			recomputeStrength(tracker);
			trackers.set(sessionId, tracker);
		}
		installResolver(ctx?.model, tracker);
		return { context: [composePhaseStateLine(tracker)] };
	});

	pi.on("session_compact", async (_event: any, ctx: any) => {
		const tracker = trackerFor(ctx);
		if (tracker) installResolver(ctx?.model, tracker);
		return undefined;
	});
}
