// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const switchUi = vi.hoisted(() => vi.fn());
const flag = vi.hoisted(() => ({ v2: true }));
vi.mock("@/v2/flag", () => ({ readUiFlag: () => flag.v2, switchUi }));
vi.mock("@/lib/api", () => ({ api: { get: () => Promise.reject(new Error("offline")) } }));
vi.mock("@/components/auth/UserMenu", () => ({ UserMenu: () => null }));

import { TopBar } from "./TopBar";

const Where = () => <output>{useLocation().pathname}</output>;
const open = (path: string) => {
  render(<MemoryRouter initialEntries={[path]}><TopBar /><Where /></MemoryRouter>);
  fireEvent.click(screen.getByRole("button", { name: "Back to new design" }));
  return screen.getByRole("status").textContent;
};

describe("way back from the classic screens", () => {
  beforeEach(() => { flag.v2 = true; switchUi.mockClear(); });
  afterEach(cleanup);

  it("opens the same workspace in the new design", () => expect(open("/knowledge-bases/2")).toBe("/w/2"));
  it("goes to the start page from the admin screen", () => expect(open("/admin")).toBe("/"));
  it("switches a browser that chose the classic design", () => {
    flag.v2 = false;
    open("/knowledge-bases/2");
    expect(switchUi).toHaveBeenCalledWith(true);
  });
});
