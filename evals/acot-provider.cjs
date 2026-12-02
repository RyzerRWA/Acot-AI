const { randomUUID } = require("node:crypto");
const scenarios = require("./scenarios.json");

// Preserve the reply for grading while removing short-lived signed link queries.
const redactLinks = (answer) => answer.replace(/(https?:\/\/[^\s)<>?]+)\?[^\s)<>]+/g, "$1");

module.exports = class AcotProvider {
  id() {
    return "acot-local-stream";
  }

  async callApi(scenarioId) {
    const scenario = scenarios.find(({ id }) => id === scenarioId);
    if (!scenario) return { error: "Unknown QA scenario: " + scenarioId };
    const sessions = new Map();
    const turns = [];
    const port = Number(process.env.ACOT_EVAL_PORT || 18080);
    for (const [index, turn] of scenario.turns.entries()) {
      const thread = turn.thread || "main";
      if (!sessions.has(thread)) sessions.set(thread, randomUUID());
      try {
        const started = performance.now();
        const response = await fetch("http://127.0.0.1:" + port + "/api/ask/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Acot-QA-Case": scenarioId + "/" + (index + 1) },
          body: JSON.stringify({ question: turn.ask, session_id: sessions.get(thread), mode: "text" }),
          signal: AbortSignal.timeout(90_000),
        });
        if (!response.ok) return { error: "Turn " + (index + 1) + " returned HTTP " + response.status };
        const frames = (await response.text()).split(/\r?\n/)
          .filter((line) => line.startsWith("data: "))
          .map((line) => JSON.parse(line.slice(6)));
        const failed = frames.find(({ type }) => type === "error");
        const done = frames.filter(({ type }) => type === "done");
        if (failed || done.length !== 1 || !done[0].response?.answer) {
          return { error: "Turn " + (index + 1) + ": " + (failed?.message || "missing or ambiguous final answer") };
        }
        const result = done[0].response;
        turns.push({
          answer: redactLinks(result.answer),
          streamed: frames.some(({ type, text }) => type === "delta" && text?.trim()),
          tokens: frames.find(({ type }) => type === "usage")?.tokens_used,
          latencyMs: Math.round(performance.now() - started),
          projects: (result.data?.projects || []).map(({ name, price }) => ({ name, price })),
          sales: (result.data?.transactions || []).map(({ project, date, price, bedrooms }) =>
            ({ project, date, price, bedrooms })),
        });
      } catch (error) {
        return { error: "Turn " + (index + 1) + ": " + error.message };
      }
    }
    return { output: { scenarioId, turns } };
  }
};
