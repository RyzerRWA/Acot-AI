const scenarios = require("./scenarios.json");

const normalized = (text) => text.toLowerCase().replace(/\s+/g, " ").trim();
const fingerprint = (rows) => rows.length ? JSON.stringify(rows.map((row) => JSON.stringify(row)).sort()) : "";

module.exports = (output) => {
  const { scenarioId, turns } = typeof output === "string" ? JSON.parse(output) : output;
  const expected = scenarios.find(({ id }) => id === scenarioId)?.turns || [];
  if (turns.length !== expected.length) return { pass: false, score: 0, reason: "Missing turns" };
  const priorByThread = new Map();
  const failures = [];
  for (const [index, turn] of turns.entries()) {
    const spec = expected[index];
    const thread = spec.thread || "main";
    const prior = priorByThread.get(thread);
    const problems = [];
    if (!turn.streamed || turn.tokens !== 0) problems.push("missing streamed text or nonzero/unknown token usage");
    if (spec.minSales && turn.sales.length < spec.minSales) problems.push("no matching sale records");
    if (spec.minProjects && turn.projects.length < spec.minProjects) problems.push("no matching projects");
    if ((spec.noSales && turn.sales.length) || (spec.noProjects && turn.projects.length)) problems.push("unexpected result cards");
    if (spec.bedrooms !== undefined && turn.sales.some(({ bedrooms }) => bedrooms !== spec.bedrooms)) {
      problems.push("sale records did not keep the new bedroom filter");
    }
    if (spec.maxProjectPriceExclusive && turn.projects.some(({ price }) =>
      typeof price !== "number" || price >= spec.maxProjectPriceExclusive)) problems.push("project outside the strict price cap");
    if (spec.changed && prior) {
      if (normalized(turn.answer) === normalized(prior.answer)) problems.push("repeated the previous reply");
      const sales = fingerprint(turn.sales);
      const projects = fingerprint(turn.projects);
      if (spec.differentMarket &&
          ((sales && sales === fingerprint(prior.sales)) || (projects && projects === fingerprint(prior.projects)))) {
        problems.push("reused the previous market's result set");
      }
    }
    priorByThread.set(thread, turn);
    if (problems.length) failures.push("turn " + (index + 1) + ": " + problems.join(", "));
  }
  return { pass: failures.length === 0, score: failures.length === 0 ? 1 : 0,
    reason: failures.join("; ") || "Stream and changed-result assertions passed" };
};
