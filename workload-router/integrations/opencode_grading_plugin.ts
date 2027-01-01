/**
 * Opt-in OpenCode grading plugin for router client-verified feedback (S2).
 *
 * This file exports exactly one function: OpenCode's legacy plugin loader
 * rejects any other module export. Do not add helper exports here; helpers
 * stay local to the module.
 *
 * The plugin does nothing unless the OpenCode worktree (real path) appears in
 * ROUTER_FEEDBACK_TRUSTED_REPOS (comma- or newline-separated directories).
 * The tee shim integrations/opencode_router_tee.py must already capture
 * pending receipts from the real X-Router-Attempt-Id response header.
 *
 * On a completed assistant work attempt, it runs tools/grade_pending.py once
 * for the newest pending receipt of that repository. It never selects a
 * session-idle event, an intermediate tool step, a failed message or a
 * compaction summary. It passes --post only when ROUTER_OUTCOME_URL is set;
 * ROUTER_OUTCOME_API_KEY comes from the environment and is never on argv.
 */

import { realpathSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const GRADE_SCRIPT = fileURLToPath(
  new URL("../tools/grade_pending.py", import.meta.url),
);

type ShellResult = { exitCode: number; stdout?: unknown; stderr?: unknown };

interface ShellPromise extends PromiseLike<ShellResult> {
  quiet(): ShellPromise;
  nothrow(): ShellPromise;
}

type BunShellLike = (
  strings: TemplateStringsArray,
  ...values: unknown[]
) => ShellPromise;

interface PluginInputLike {
  worktree?: string;
  directory?: string;
  $?: BunShellLike;
}

interface AssistantInfoLike {
  id?: unknown;
  role?: unknown;
  finish?: unknown;
  summary?: unknown;
  error?: unknown;
  time?: { completed?: unknown };
}

interface EventLike {
  type?: unknown;
  properties?: { info?: AssistantInfoLike };
}

interface HooksLike {
  event?: (input: { event: EventLike }) => Promise<void>;
}

const NON_FINAL_FINISH = new Set([
  "tool-calls",
  "tool_calls",
  "unknown",
  "error",
]);

function trustedRepos(): string[] {
  const raw = process.env.ROUTER_FEEDBACK_TRUSTED_REPOS;
  if (!raw) return [];
  const out = new Set<string>();
  for (const part of raw.split(/[\n,]/)) {
    const value = part.trim();
    if (!value) continue;
    try {
      out.add(realpathSync(value));
    } catch {
      // Missing paths in the trust list are ignored.
    }
  }
  return [...out];
}

function isCompletedWorkAttempt(info: AssistantInfoLike | undefined): boolean {
  if (!info || typeof info !== "object") return false;
  if (info.role !== "assistant") return false;
  if (info.summary === true || info.error) return false;
  if (typeof info.finish !== "string" || info.finish.length === 0) return false;
  if (NON_FINAL_FINISH.has(info.finish)) return false;
  if (!info.time || typeof info.time.completed !== "number") return false;
  return true;
}

export const RouterGradingPlugin = async (
  input: PluginInputLike,
): Promise<HooksLike> => {
  const shell = input.$;
  const worktreeRaw = input.worktree || input.directory || "";
  if (!shell || !worktreeRaw) return {};
  let worktree: string;
  try {
    worktree = realpathSync(worktreeRaw);
  } catch {
    return {};
  }
  if (!trustedRepos().includes(worktree)) return {};

  const stateDir =
    process.env.ROUTER_FEEDBACK_STATE_DIR ||
    path.join(os.homedir(), ".cache", "router-feedback");
  const python = process.env.ROUTER_FEEDBACK_PYTHON || "python3";
  const startedAt = Date.now() / 1000;
  const seen = new Set<string>();
  let running = false;
  let rerun = false;

  const runGrade = async (): Promise<void> => {
    const args = [
      GRADE_SCRIPT,
      "--repo",
      worktree,
      "--state-dir",
      stateDir,
      "--trusted-repo",
      "--since",
      startedAt.toFixed(3),
    ];
    if (process.env.ROUTER_OUTCOME_URL) args.push("--post");
    try {
      const result = await shell`${[python, ...args]}`
        .quiet()
        .nothrow();
      if (result.exitCode !== 0) {
        console.error(
          `[router-grading] grade_pending exit ${result.exitCode}`,
        );
      }
    } catch {
      // Grading must never break or block the OpenCode client.
    }
  };

  const trigger = async (): Promise<void> => {
    if (running) {
      rerun = true;
      return;
    }
    running = true;
    try {
      await runGrade();
    } finally {
      running = false;
      if (rerun) {
        rerun = false;
        void trigger();
      }
    }
  };

  return {
    event: async ({ event }) => {
      if (!event || event.type !== "message.updated") return;
      const info = event.properties?.info;
      if (!isCompletedWorkAttempt(info)) return;
      const id = typeof info?.id === "string" ? info.id : "";
      if (id) {
        if (seen.has(id)) return;
        if (seen.size >= 1000) seen.clear();
        seen.add(id);
      }
      void trigger();
    },
  };
};
