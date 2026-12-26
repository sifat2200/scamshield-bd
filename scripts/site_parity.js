// Run the browser engine under Node on a list of messages.
// usage: node site_parity.js engine.js model.json messages.json  (prints JSON)
"use strict";
const fs = require("fs");
const path = require("path");
const [engineFile, modelFile, messagesFile] = process.argv.slice(2);
const {createEngine} = require(path.resolve(engineFile));
const engine = createEngine(JSON.parse(fs.readFileSync(modelFile, "utf8")));
const messages = JSON.parse(fs.readFileSync(messagesFile, "utf8"));
process.stdout.write(JSON.stringify(messages.map(m => engine.predict(m))));
