import assert from "node:assert/strict";
import test from "node:test";
import { ComputaCoClient, decomposeGuiInstruction, NeurosymbolicHarness } from "../dist/index.js";

test("Wave 14: decomposeGuiInstruction handles delete file and rename/copy file subgoals with verifiable postconditions", () => {
  const sgs = decomposeGuiInstruction(
    "create a file draft.txt containing 'wave14 ok' and then rename file draft.txt to final.txt and then copy final.txt to backup.txt and then delete file draft.txt",
  );
  assert.equal(sgs.length, 5);
  assert.equal(sgs[0].kind, "open_app");
  assert.equal(sgs[1].kind, "shell_command");
  assert.deepEqual(sgs[1].expectedFile, { path: "draft.txt", content: "wave14 ok" });
  assert.equal(sgs[2].kind, "shell_command");
  assert.match(sgs[2].command, /^mv 'draft\.txt' 'final\.txt'$/);
  assert.deepEqual(sgs[2].expectedFile, { path: "final.txt" });
  assert.equal(sgs[3].kind, "shell_command");
  assert.match(sgs[3].command, /^cp -r 'final\.txt' 'backup\.txt'$/);
  assert.deepEqual(sgs[3].expectedFile, { path: "backup.txt" });
  assert.equal(sgs[4].kind, "shell_command");
  assert.match(sgs[4].command, /^rm -f 'draft\.txt'$/);
  assert.equal(sgs[4].expectedDeletedFile, "draft.txt");
});

test("Wave 14: ComputaCoClient.actWithHarness follows <a href> links on browser sessions and surfaces upstream outcome errors fail-closed", async () => {
  const executed = [];
  let failNext = false;
  const mockFetch = async (url, init = {}) => {
    const u = String(url);
    const method = init.method || "GET";
    if (u.endsWith("/v1/browser/sessions") && method === "POST") {
      return new Response(JSON.stringify({ id: "bs_wave14" }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_wave14") && method === "GET") {
      return new Response(JSON.stringify({ id: "bs_wave14", url: "https://httpbin.org/links/5/0" }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_wave14/links") && method === "GET") {
      return new Response(
        JSON.stringify({
          links: [
            { text: "Page 3", href: "https://httpbin.org/links/5/3" },
            { text: "Broken Link", href: "https://unreachable.invalid/page" },
          ],
        }),
        { status: 200 },
      );
    }
    if (u.endsWith("/v1/browser/sessions/bs_wave14/actions") && method === "POST") {
      const body = JSON.parse(String(init.body || "{}"));
      executed.push(...(body.actions || []));
      if (failNext) {
        return new Response(
          JSON.stringify({
            outcomes: [
              {
                success: false,
                error: { code: "action_failed", message: "the host outside the world did not answer usably" },
              },
            ],
          }),
          { status: 200 },
        );
      }
      return new Response(JSON.stringify({ outcomes: [{ success: true }] }), { status: 200 });
    }
    if (u.endsWith("/v1/browser/sessions/bs_wave14/screenshot")) {
      return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200 });
    }
    return new Response("{}", { status: 200 });
  };

  const client = new ComputaCoClient({ apiKey: "test_key", fetchImpl: mockFetch });
  const vm = await client.spinUpVm({ template: "browser" });
  const harness = new NeurosymbolicHarness({ variant: "small" });

  const okRes = await client.actWithHarness(vm, harness, "click Page 3 link");
  assert.equal(okRes.verified, true);
  assert.equal(executed.length, 1);
  assert.deepEqual(executed[0], {
    family: "browser.v1",
    op: "navigate",
    payload: { url: "https://httpbin.org/links/5/3" },
  });

  failNext = true;
  const badRes = await client.actWithHarness(vm, harness, "click Broken Link");
  assert.equal(badRes.verified, false);
  assert.match(badRes.abstainedReason || "", /the host outside the world did not answer usably/);
});
