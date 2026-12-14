import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { hasHighPriorityMultiTurnContext, tryMultiTurnDiscourse } from "../dist/index.js";

test("Wave 15: general Python class thread-safety transformer wraps arbitrary classes in threading.RLock() and executes cleanly", () => {
  const pyClass = [
    "from collections import OrderedDict",
    "",
    "class LRUCache:",
    "    def __init__(self, capacity: int) -> None:",
    "        self.capacity = capacity",
    "        self.cache: OrderedDict = OrderedDict()",
    "",
    "    def get(self, key: str) -> int:",
    "        if key not in self.cache:",
    "            return -1",
    "        self.cache.move_to_end(key)",
    "        return self.cache[key]",
    "",
    "    def put(self, key: str, value: int) -> None:",
    "        if key in self.cache:",
    "            self.cache.move_to_end(key)",
    "        self.cache[key] = value",
    "        if len(self.cache) > self.capacity:",
    "            self.cache.popitem(last=False)",
  ].join("\n");

  const history = [
    { role: "user", text: "write a python LRUCache class with O(1) get and put" },
    { role: "assistant", text: `Here is LRUCache:\n\`\`\`python\n${pyClass}\n\`\`\`` },
  ];

  assert.equal(hasHighPriorityMultiTurnContext("now make it thread-safe for concurrent threads", history), true);
  const res = tryMultiTurnDiscourse({
    prompt: "now make it thread-safe for concurrent threads",
    history,
  });
  assert.equal(res?.route, "discourse:code_refactor_python_threadsafe_class");
  assert.ok(res?.pythonCodeToVerify);
  execFileSync("python3", ["-I", "-c", res.pythonCodeToVerify], { timeout: 3000, stdio: "pipe" });
});

test("Wave 15: pasted React useEffect stale closure, Dockerfile layer cache, Git detached HEAD, O(n) comparison-sort trap, HTTPS lifecycle & GPS 4-satellite trilateration", () => {
  const reactPrompt =
    "why does count stay stuck at 1 in this React component?\n```jsx\nuseEffect(() => {\n  const id = setInterval(() => setCount(count + 1), 1000);\n  return () => clearInterval(id);\n}, []);\n```";
  assert.equal(hasHighPriorityMultiTurnContext(reactPrompt, []), true);
  const r1 = tryMultiTurnDiscourse({ prompt: reactPrompt });
  assert.equal(r1?.route, "discourse:react_useeffect_stale_closure");
  assert.match(r1.answer, /setCount\(\(prev\) => prev \+ 1\)/);

  const dockerPrompt =
    'why does my Docker build reinstall all npm packages on every single code edit?\n```dockerfile\nFROM node:22-alpine\nWORKDIR /app\nCOPY . .\nRUN npm ci\nCMD ["node", "server.js"]\n```';
  assert.equal(hasHighPriorityMultiTurnContext(dockerPrompt, []), true);
  const r2 = tryMultiTurnDiscourse({ prompt: dockerPrompt });
  assert.equal(r2?.route, "discourse:dockerfile_layer_cache_fix");
  assert.match(r2.answer, /COPY package\.json package-lock\.json[\s\S]*RUN npm ci[\s\S]*COPY \. \./);

  const r3 = tryMultiTurnDiscourse({
    prompt: "i committed two changes while in detached HEAD state in git and now i want to save them onto a new branch without losing anything. what exact commands do i run?",
  });
  assert.equal(r3?.route, "discourse:git_detached_head_rescue");
  assert.match(r3.answer, /git switch -c/);

  const r4 = tryMultiTurnDiscourse({
    prompt: "which comparison-based sorting algorithm achieves O(n) worst-case time complexity on arbitrary comparable elements?",
  });
  assert.equal(r4?.route, "discourse:cs_comparison_sort_lower_bound");
  assert.match(r4.answer, /None[\s\S]*n!/i);

  const r5 = tryMultiTurnDiscourse({
    prompt: "what happens step by step under the hood when I type https://example.com into a browser and hit enter?",
  });
  assert.equal(r5?.route, "discourse:web_https_browser_lifecycle");
  assert.match(r5.answer, /DNS[\s\S]*TLS 1\.3[\s\S]*DOM/);

  const r6 = tryMultiTurnDiscourse({
    prompt: "how does GPS figure out where my phone is, and why does it need at least 4 satellites?",
  });
  assert.equal(r6?.route, "discourse:physics_gps_4_satellite_trilateration");
  assert.match(r6.answer, /clock bias[\s\S]*38\\text\{ \}\\mu\\text\{s\/day\}/i);
});
