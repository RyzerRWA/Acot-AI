const scenarios = require("./scenarios.json");

module.exports = {
  description: "ACOT local streaming chat regression",
  prompts: ["{{scenario}}"],
  providers: ["file://./acot-provider.cjs"],
  tests: scenarios.map(({ id }) => ({
    description: id,
    vars: { scenario: id },
    assert: [{ type: "javascript", value: "file://./check-stream.cjs" }],
  })),
};
