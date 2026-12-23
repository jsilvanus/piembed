import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createApp } from "../src/app.js";
import { decide, readAccessKeys, readEnforceMode, routeLevel, levelFromAuthorization } from "../src/access.js";

const KEYS = {
  PIEMBED_KEY_VIEW: "key-view",
  PIEMBED_KEY_CONTENT_CREATION: "key-content",
  PIEMBED_KEY_OPERATE: "key-operate",
  PIEMBED_KEY_SETUP: "key-setup",
  PIEMBED_KEY_ADMIN: "key-admin",
};

function appFor(mode: "off" | "log" | "on") {
  const keys = readAccessKeys(KEYS, "PIEMBED");
  return createApp({ startHealthLoop: false, config: { access: { mode, keys } } }).app;
}

const bearer = (key: string) => ({ authorization: `Bearer ${key}` });

describe("piembed access levels", () => {
  it("flag, keys and classes", () => {
    assert.equal(readEnforceMode({}, "PIEMBED"), "off");
    const keys = readAccessKeys(KEYS, "PIEMBED");
    assert.equal(levelFromAuthorization("Bearer key-setup", keys), "setup");
    assert.equal(routeLevel("POST", "/api/v1/embed"), "operate");
    assert.equal(routeLevel("POST", "/api/v1/models/load"), "setup");
    assert.equal(decide("POST", "/api/v1/embed", "Bearer key-view", keys).status, 403);
  });

  it("off: no token needed for models; log serves refused requests", async () => {
    const off = appFor("off");
    assert.notEqual((await off.inject({ method: "GET", url: "/api/v1/models" })).statusCode, 401);
    await off.close();
    const log = appFor("log");
    assert.notEqual((await log.inject({ method: "GET", url: "/api/v1/models" })).statusCode, 401);
    await log.close();
  });

  it("on: 401, 403, then served; health open", async () => {
    const app = appFor("on");
    try {
      assert.equal((await app.inject({ method: "GET", url: "/health" })).statusCode, 200);
      assert.equal((await app.inject({ method: "GET", url: "/api/v1/models" })).statusCode, 401);
      assert.equal((await app.inject({ method: "GET", url: "/api/v1/models", headers: bearer("key-view") })).statusCode, 200);
      assert.equal((await app.inject({ method: "POST", url: "/api/v1/models/load", headers: bearer("key-operate"), payload: {} })).statusCode, 403);
      assert.equal((await app.inject({ method: "POST", url: "/api/v1/embed", payload: {} })).statusCode, 401);
      const ok = await app.inject({ method: "POST", url: "/api/v1/models/load", headers: bearer("key-setup"), payload: {} });
      assert.notEqual(ok.statusCode, 401);
      assert.notEqual(ok.statusCode, 403);
    } finally {
      await app.close();
    }
  });
});
