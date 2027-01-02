import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import { RouterGradingPlugin } from "../integrations/opencode_grading_plugin.ts";

type ShellCall = { argv: unknown };

interface FakeShell {
  calls: ShellCall[];
  shell: any;
}

function fakeShell(exitCode = 0, throwOnRun = false): FakeShell {
  const calls: ShellCall[] = [];
  const shell = (strings: TemplateStringsArray, ...values: unknown[]) => {
    calls.push({ argv: values[0] });
    if (throwOnRun) throw new Error("shell unavailable");
    const result = { exitCode, stdout: "", stderr: "" };
    const chain: any = {
      quiet() {
        return chain;
      },
      nothrow() {
        return chain;
      },
      then(resolve: any, reject: any) {
        return Promise.resolve(result).then(resolve, reject);
      },
    };
    return chain;
  };
  return { calls, shell };
}

const tempDirs: string[] = [];
const savedEnv = { ...process.env };

function makeWorktree(): string {
  const dir = realpathSync(mkdtempSync(path.join(os.tmpdir(), "oc-grading-")));
  tempDirs.push(dir);
  return dir;
}

function completedEvent(
  id = "msg_1",
  overrides: Record<string, unknown> = {},
): any {
  return {
    type: "message.updated",
    properties: {
      info: {
        id,
        role: "assistant",
        finish: "stop",
        time: { created: 1, completed: 2 },
        ...overrides,
      },
    },
  };
}

async function settle(): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, 5));
}

beforeEach(() => {
  process.env = { ...savedEnv };
  delete process.env.ROUTER_FEEDBACK_TRUSTED_REPOS;
  delete process.env.ROUTER_FEEDBACK_STATE_DIR;
  delete process.env.ROUTER_FEEDBACK_PYTHON;
  delete process.env.ROUTER_OUTCOME_URL;
  delete process.env.ROUTER_OUTCOME_API_KEY;
});

afterEach(() => {
  process.env = { ...savedEnv };
  while (tempDirs.length) rmSync(tempDirs.pop()!, { recursive: true, force: true });
});

describe("RouterGradingPlugin", () => {
  test("does nothing unless the worktree is explicitly trusted", async () => {
    const worktree = makeWorktree();
    const fake = fakeShell();
    const hooks = await RouterGradingPlugin({ worktree, $: fake.shell });
    expect(hooks.event).toBeUndefined();

    process.env.ROUTER_FEEDBACK_TRUSTED_REPOS = `/other, ${worktree}`;
    const trustedFake = fakeShell();
    const trusted = await RouterGradingPlugin({
      worktree,
      $: trustedFake.shell,
    });
    expect(typeof trusted.event).toBe("function");
    expect(trustedFake.calls.length).toBe(0);
  });

  test("ignores tool steps, unknown finishes, errors, summaries and idle", async () => {
    const worktree = makeWorktree();
    process.env.ROUTER_FEEDBACK_TRUSTED_REPOS = worktree;
    const fake = fakeShell();
    const hooks = await RouterGradingPlugin({ worktree, $: fake.shell });
    const events = [
      completedEvent("tool", { finish: "tool-calls" }),
      completedEvent("unknown", { finish: "unknown" }),
      completedEvent("error-finish", { finish: "error" }),
      completedEvent("error-field", { error: { name: "UnknownError" } }),
      completedEvent("summary", { summary: true }),
      completedEvent("incomplete", { time: { created: 1 } }),
      completedEvent("user", { role: "user" }),
      { type: "session.idle", properties: { sessionID: "s" } },
      { type: "message.updated", properties: {} },
    ];
    for (const event of events) {
      await hooks.event!({ event });
    }
    await settle();
    expect(fake.calls.length).toBe(0);
  });

  test("runs grade_pending once per completed assistant message", async () => {
    const worktree = makeWorktree();
    const stateDir = path.join(worktree, "state");
    process.env.ROUTER_FEEDBACK_TRUSTED_REPOS = worktree;
    process.env.ROUTER_FEEDBACK_STATE_DIR = stateDir;
    process.env.ROUTER_FEEDBACK_PYTHON = "/opt/py";
    const fake = fakeShell();
    const hooks = await RouterGradingPlugin({ worktree, $: fake.shell });

    await hooks.event!({ event: completedEvent("m1") });
    await settle();
    await hooks.event!({ event: completedEvent("m1") });
    await settle();
    expect(fake.calls.length).toBe(1);
    const argv = fake.calls[0].argv as string[];
    expect(argv[0]).toBe("/opt/py");
    expect(argv[1].endsWith("tools/grade_pending.py")).toBe(true);
    expect(argv).toContain("--repo");
    expect(argv[argv.indexOf("--repo") + 1]).toBe(worktree);
    expect(argv[argv.indexOf("--state-dir") + 1]).toBe(stateDir);
    expect(argv).toContain("--trusted-repo");
    expect(argv[argv.indexOf("--since") + 1]).toMatch(/^\d+\.\d{3}$/);
    expect(argv).not.toContain("--post");
    expect(argv.join(" ")).not.toContain("ROUTER_OUTCOME_API_KEY");

    await hooks.event!({ event: completedEvent("m2", { finish: "length" }) });
    await settle();
    expect(fake.calls.length).toBe(2);
  });

  test("posts only when the outcome URL exists and never puts secrets on argv", async () => {
    const worktree = makeWorktree();
    process.env.ROUTER_FEEDBACK_TRUSTED_REPOS = worktree;
    process.env.ROUTER_OUTCOME_URL = "https://router.example/v1/router/outcome";
    process.env.ROUTER_OUTCOME_API_KEY = "top-secret-token";
    const fake = fakeShell();
    const hooks = await RouterGradingPlugin({ worktree, $: fake.shell });
    await hooks.event!({ event: completedEvent("m1") });
    await settle();
    const argv = fake.calls[0].argv as string[];
    expect(argv).toContain("--post");
    expect(argv.join(" ")).not.toContain("top-secret-token");
    expect(process.env.ROUTER_OUTCOME_API_KEY).toBe("top-secret-token");
  });

  test("shell failures and nonzero exits never reject the event hook", async () => {
    const worktree = makeWorktree();
    process.env.ROUTER_FEEDBACK_TRUSTED_REPOS = worktree;
    const originalError = console.error;
    const errors: unknown[] = [];
    console.error = (...args: unknown[]) => errors.push(args);
    try {
      const failing = fakeShell(1);
      const hooks = await RouterGradingPlugin({
        worktree,
        $: failing.shell,
      });
      await expect(
        hooks.event!({ event: completedEvent("m1") }),
      ).resolves.toBeUndefined();
      await settle();
      expect(errors.length).toBe(1);

      const throwing = fakeShell(0, true);
      const hooks2 = await RouterGradingPlugin({
        worktree,
        $: throwing.shell,
      });
      await expect(
        hooks2.event!({ event: completedEvent("m2") }),
      ).resolves.toBeUndefined();
      await settle();
    } finally {
      console.error = originalError;
    }
  });
});
