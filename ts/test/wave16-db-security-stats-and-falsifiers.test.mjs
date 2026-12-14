import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { hasHighPriorityMultiTurnContext, SoftHardProofPlanner, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 16: SoftHardProofPlanner falsifies false universal analysis & linear-algebra theorems by explicit counterexample", () => {
  const planner = new SoftHardProofPlanner();

  const c0 = planner.proveMathGoal("prove that every continuous function f: R -> R is differentiable everywhere");
  assert.equal(c0.verdict, "FALSIFIED");
  assert.match(c0.counterexample || "", /\|x\|/);

  const mat = planner.proveMathGoal("prove that all 2x2 matrices commute");
  assert.equal(mat.verdict, "FALSIFIED");
  assert.match(mat.counterexample || "", /AB = \[\[1,0\]/);

  const seq = planner.proveMathGoal("prove that every bounded sequence converges");
  assert.equal(seq.verdict, "FALSIFIED");
  assert.match(seq.counterexample || "", /\(-1\)\^n/);
});

test("Wave 16: stateful multi-turn vector statistics recomputes after explicit & Tukey IQR outlier removal", () => {
  const history = [
    { role: "user", text: "compute the mean and median of [12, 14, 15, 13, 16, 290]" },
    { role: "assistant", text: "Mean: 60, Median: 14.5" },
  ];
  assert.equal(hasHighPriorityMultiTurnContext("now drop the outlier 290 and recompute the mean and median", history), true);

  const explicitDrop = tryMultiTurnDiscourse({
    prompt: "now drop the outlier 290 and recompute the mean and median",
    history,
  });
  assert.equal(explicitDrop?.route, "discourse:math_multiturn_vector_statistics");
  assert.match(explicitDrop.answer, /\*\*Mean:\*\*\s*\*\*14\*\*[\s\S]*\*\*Median:\*\*\s*\*\*14\*\*/);

  const iqrDrop = tryMultiTurnDiscourse({
    prompt: "drop the outliers and recompute mean and median",
    history,
  });
  assert.equal(iqrDrop?.route, "discourse:math_multiturn_vector_statistics");
  assert.match(iqrDrop.answer, /Tukey[\s\S]*\*\*Mean:\*\*\s*\*\*14\*\*/);
});

test("Wave 16: 1D discrete diffusion simulator, interval merge, BST validation, Postgres functional index, N+1 ORM, JWT XSS/CSRF & ReDoS", () => {
  const diff = tryMultiTurnDiscourse({
    prompt: "can you write a tiny Python simulation of 1D discrete diffusion across a 7-cell array over 12 steps?",
  });
  assert.equal(diff?.route, "code:simulation_1d_diffusion");
  execFileSync("python3", ["-I", "-c", diff.pythonCodeToVerify], { timeout: 3000, stdio: "pipe" });

  const iv = tryMultiTurnDiscourse({ prompt: "write a Python function to merge overlapping intervals" });
  assert.equal(iv?.route, "code:intervals_merge");
  execFileSync("python3", ["-I", "-c", iv.pythonCodeToVerify], { timeout: 3000, stdio: "pipe" });

  const bst = tryMultiTurnDiscourse({ prompt: "write a Python function to validate a binary search tree" });
  assert.equal(bst?.route, "code:tree_validate_bst");
  execFileSync("python3", ["-I", "-c", bst.pythonCodeToVerify], { timeout: 3000, stdio: "pipe" });

  const pg = tryMultiTurnDiscourse({
    prompt: "my Postgres query takes 4 seconds on a 5M-row users table with `WHERE LOWER(email) = 'alice@example.com'` even though i already created an index on `email`. why?",
  });
  assert.equal(pg?.route, "discourse:db_postgres_functional_index");
  assert.match(pg.answer, /CREATE INDEX CONCURRENTLY users_email_lower_idx/);

  const n1 = tryMultiTurnDiscourse({
    prompt: "our `/api/orders` endpoint executes 201 SQL queries to render 200 orders with their customer names. what is this bug called and how do you fix it?",
  });
  assert.equal(n1?.route, "discourse:db_n_plus_one_queries");
  assert.match(n1.answer, /N\+1 Query Problem[\s\S]*JOIN/);

  const jwt = tryMultiTurnDiscourse({
    prompt: "why do security engineers warn against storing auth JWTs in localStorage, and what CSRF gotcha do i have to handle with HttpOnly cookies?",
  });
  assert.equal(jwt?.route, "discourse:security_jwt_localstorage_vs_cookies");
  assert.match(jwt.answer, /XSS[\s\S]*SameSite=Lax/);

  const redos = tryMultiTurnDiscourse({
    prompt: "why did my Node.js server freeze at 100% CPU on a 40-character string matching `/^(a+)+$/`?",
  });
  assert.equal(redos?.route, "discourse:security_regex_redos_backtracking");
  assert.match(redos.answer, /ReDoS[\s\S]*\/\^a\+\$\//);
});
