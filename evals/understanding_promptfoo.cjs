const fs = require("node:fs");

const rows = fs.readFileSync(process.env.ACOT_NLU_RESULTS, "utf8")
  .trim().split(/\r?\n/).map(JSON.parse);

module.exports = {
  description: "ACOT router-only assertions over captured structured decisions",
  prompts: ["{{caseId}}"],
  providers: ["echo"],
  tests: rows.map(({ id, checks }) => ({
    description: id,
    vars: { caseId: id, checks },
    assert: Object.keys(checks).map((field) => ({
      type: "javascript",
      value: `return {
        pass: context.vars.checks[${JSON.stringify(field)}],
        score: Number(context.vars.checks[${JSON.stringify(field)}]),
        reason: ${JSON.stringify(field)}
      }`,
    })),
  })),
};
