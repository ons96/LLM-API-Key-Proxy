import { afterEach, describe, expect, test } from "bun:test";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import ompPhaseRouter, {
	applyClassification,
	buildSignalHeaders,
	classifyText,
	composePhaseStateLine,
	createPhaseTracker,
	decideStrength,
	detectSpec,
	pickInitialPhase,
	recomputeStrength,
} from "../integrations/omp_phase_router.ts";

const tempDirs: string[] = [];

async function tempDir(): Promise<string> {
	const dir = await fs.mkdtemp(path.join(os.tmpdir(), "omp-phase-router-"));
	tempDirs.push(dir);
	return dir;
}

afterEach(async () => {
	while (tempDirs.length) {
		const dir = tempDirs.pop();
		if (dir) await fs.rm(dir, { recursive: true, force: true });
	}
});

function fakePi() {
	const handlers = new Map<string, Array<(event?: any, ctx?: any) => any>>();
	const pi = {
		on(name: string, handler: (event?: any, ctx?: any) => any) {
			const list = handlers.get(name) ?? [];
			list.push(handler);
			handlers.set(name, list);
		},
	};
	return {
		pi,
		async emit(name: string, event: any, ctx: any) {
			let result: any;
			for (const handler of handlers.get(name) ?? []) {
				result = await handler(event, ctx);
			}
			return result;
		},
	};
}

function fakeModel(provider = "vps-gateway", headers?: Record<string, string>) {
	return {
		provider,
		id: "auto",
		headers: headers ? { ...headers } : undefined,
		resolveHeaders: headers
			? async () => ({ ...headers })
			: undefined,
	} as any;
}

function fakeCtx(model: any, cwd: string, sessionId = "sess-1") {
	return {
		cwd,
		model,
		sessionManager: { getSessionId: () => sessionId },
	};
}

describe("classifier and phase state", () => {
	test("classifies coding and non-coding prompts", () => {
		expect(classifyText("implement a parser for the config file").category).toBe("config_change");
		expect(classifyText("implement a parser widget").category).toBe("agentic_coding");
		expect(classifyText("fix the failing test").category).toBe("coding_fix");
		expect(classifyText("what is the capital of France?").category).toBe("simple_question");
		expect(classifyText("   ").category).toBe("other");
	});

	test("picks initial phase from SPEC.md freshness", async () => {
		const dir = await tempDir();
		expect(pickInitialPhase(await detectSpec(dir))).toBe("plan");
		await fs.writeFile(path.join(dir, "SPEC.md"), "# Spec\n", "utf8");
		const spec = await detectSpec(dir);
		expect(spec.exists).toBe(true);
		expect(pickInitialPhase(spec)).toBe("build_exploration");
		expect(pickInitialPhase({ exists: true, ageMs: 8 * 24 * 3600 * 1000 })).toBe("plan");
	});

	test("decides methodology strength", () => {
		expect(decideStrength({ category: "other", phase: "plan", consecutiveFailures: 0, bouncedThisSession: false })).toBe("none");
		expect(decideStrength({ category: "agentic_coding", phase: "plan", consecutiveFailures: 0, bouncedThisSession: false })).toBe("rigorous");
		expect(decideStrength({ category: "agentic_coding", phase: "build_iteration", consecutiveFailures: 0, bouncedThisSession: false })).toBe("standard");
		expect(decideStrength({ category: "agentic_coding", phase: "build_iteration", consecutiveFailures: 2, bouncedThisSession: false })).toBe("rigorous");
	});

	test("applies category mapping only when a spec exists", () => {
		const tracker = createPhaseTracker("s", "/tmp");
		applyClassification(tracker, "fix the failing test");
		expect(tracker.currentCategory).toBe("coding_fix");
		expect(tracker.currentPhase).toBe("plan");
		tracker.specStatus = { exists: true, path: "/tmp/SPEC.md", ageMs: 0 };
		applyClassification(tracker, "fix the failing test");
		expect(tracker.currentPhase).toBe("build_iteration");
	});
});

describe("prompt header emission", () => {
	test("emits the signal headers and preserves static model headers", async () => {
		const dir = await tempDir();
		const model = fakeModel("vps-gateway", { "X-Static": "1" });
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		const ctx = fakeCtx(model, dir, "session-abc");
		await harness.emit("session_start", { type: "session_start" }, ctx);
		await harness.emit("before_agent_start", { type: "before_agent_start", reason: "prompt", prompt: "implement a widget" }, ctx);
		const headers = await model.resolveHeaders();
		expect(headers["X-Static"]).toBe("1");
		expect(headers["X-Session-Id"]).toBe("session-abc");
		expect(headers["X-Phase-Router-Phase"]).toBe("plan");
		expect(headers["X-Phase-Router-Category"]).toBe("agentic_coding");
		expect(headers["X-Phase-Router-Spec-Strength"]).toBe("rigorous");
		expect(headers["X-Phase-Router-Routing-Model"]).toBe("vps-gateway/agent-oracle");
		expect(headers["X-Phase-Router-Ambiguous"]).toBe("0");
	});

	test("keeps the original resolver bound to its model", async () => {
		const dir = await tempDir();
		const model = fakeModel("vps-gateway");
		model.resolveHeaders = async function (this: any) {
			return { "X-Owner": this === model ? "yes" : "no" };
		};
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		const ctx = fakeCtx(model, dir, "session-bound");
		await harness.emit("session_start", { type: "session_start" }, ctx);
		const headers = await model.resolveHeaders();
		expect(headers["X-Owner"]).toBe("yes");
		expect(headers["X-Session-Id"]).toBe("session-bound");
	});

	test("leaves non-target providers untouched", async () => {
		const dir = await tempDir();
		const model = fakeModel("other-provider");
		const original = async () => ({ "X-Other": "1" });
		model.resolveHeaders = original;
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		await harness.emit("session_start", { type: "session_start" }, fakeCtx(model, dir));
		expect(model.resolveHeaders).toBe(original);
		expect(await model.resolveHeaders()).toEqual({ "X-Other": "1" });
	});

	test("tool failures bounce the phase and headers update without re-registration", async () => {
		const dir = await tempDir();
		await fs.writeFile(path.join(dir, "SPEC.md"), "# Spec\n", "utf8");
		const model = fakeModel();
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		const ctx = fakeCtx(model, dir, "session-bounce");
		await harness.emit("session_start", { type: "session_start" }, ctx);
		await harness.emit("before_agent_start", { type: "before_agent_start", reason: "prompt", prompt: "fix the failing parser" }, ctx);
		expect((await model.resolveHeaders())["X-Phase-Router-Phase"]).toBe("build_iteration");
		for (let attempt = 0; attempt < 3; attempt += 1) {
			const result = await harness.emit(
				"tool_result",
				{ type: "tool_result", toolName: "bash", isError: true, content: [{ type: "text", text: "tests failed" }] },
				ctx,
			);
			expect(result).toBeUndefined();
		}
		const headers = await model.resolveHeaders();
		expect(headers["X-Phase-Router-Phase"]).toBe("plan");
		expect(headers["X-Phase-Router-Spec-Strength"]).toBe("light");
	});

	test("successful exploration tool result advances to build_iteration", async () => {
		const dir = await tempDir();
		await fs.writeFile(path.join(dir, "SPEC.md"), "# Spec\n", "utf8");
		const model = fakeModel();
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		const ctx = fakeCtx(model, dir, "session-explore");
		await harness.emit("session_start", { type: "session_start" }, ctx);
		expect((await model.resolveHeaders())["X-Phase-Router-Phase"]).toBe("build_exploration");
		await harness.emit(
			"tool_result",
			{ type: "tool_result", toolName: "bash", isError: false, content: [{ type: "text", text: "ok" }] },
			ctx,
		);
		expect((await model.resolveHeaders())["X-Phase-Router-Phase"]).toBe("build_iteration");
	});
});

describe("compaction state", () => {
	test("adds a phase state line to compaction context", async () => {
		const dir = await tempDir();
		const model = fakeModel();
		const harness = fakePi();
		ompPhaseRouter(harness.pi);
		const ctx = fakeCtx(model, dir, "session-compact");
		await harness.emit("session_start", { type: "session_start" }, ctx);
		await harness.emit("before_agent_start", { type: "before_agent_start", reason: "prompt", prompt: "implement a widget" }, ctx);
		const result = await harness.emit(
			"session.compacting",
			{ type: "session.compacting", sessionId: "session-compact", messages: [] },
			ctx,
		);
		expect(result.context).toHaveLength(1);
		expect(result.context[0]).toContain("phase=plan");
		expect(result.context[0]).toContain("category=agentic_coding");
		expect(result.context[0]).toContain("spec_strength=rigorous");
		expect(result.context[0]).toContain("routing_model=vps-gateway/agent-oracle");
	});

	test("state line matches tracker and headers after phase change", () => {
		const tracker = createPhaseTracker("s", "/tmp");
		tracker.currentCategory = "agentic_coding";
		tracker.specStatus = { exists: true, path: "/tmp/SPEC.md", ageMs: 0 };
		applyClassification(tracker, "implement a widget");
		recomputeStrength(tracker);
		expect(composePhaseStateLine(tracker)).toContain("phase=build_exploration");
		expect(buildSignalHeaders(tracker)["X-Phase-Router-Phase"]).toBe("build_exploration");
	});
});
