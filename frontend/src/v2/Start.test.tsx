// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { api } from "@/lib/api";
import { Start } from "./Start";

function open() {
  render(
    <StrictMode><QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={["/"]}>
        <Routes>
          <Route path="/" element={<Start />} />
          <Route path="/w/:ws" element={<p>chat</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider></StrictMode>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("start", () => {
  it("goes straight to the chat of the first workspace", async () => {
    vi.spyOn(api, "get").mockResolvedValue([{ id: 7, name: "A" }]);
    open();
    expect(await screen.findByText("chat")).toBeTruthy();
  });
  it("makes one workspace when there is none, and opens it", async () => {
    let list: object[] = [];
    vi.spyOn(api, "get").mockImplementation(async () => list as never);
    const post = vi.spyOn(api, "post").mockImplementation(async () => (list = [{ id: 1, name: "My workspace" }])[0] as never);
    open();
    expect(await screen.findByText("chat")).toBeTruthy();
    expect(post).toHaveBeenCalledTimes(1);
    expect(post).toHaveBeenCalledWith("/workspaces", { name: "My workspace" });
  });
  it("offers a retry when the workspace could not be made", async () => {
    let list: object[] = [];
    vi.spyOn(api, "get").mockImplementation(async () => list as never);
    const post = vi.spyOn(api, "post").mockRejectedValueOnce(new Error("down"));
    open();
    const again = await screen.findByRole("button", { name: "Try again" });
    post.mockImplementation(async () => (list = [{ id: 1, name: "My workspace" }])[0] as never);
    fireEvent.click(again);
    expect(await screen.findByText("chat")).toBeTruthy();
    expect(post).toHaveBeenCalledTimes(2);
  });
  it("offers a retry when the server does not answer", async () => {
    vi.spyOn(api, "get").mockRejectedValue(new Error("down"));
    open();
    expect(await screen.findByRole("button", { name: "Try again" })).toBeTruthy();
  });
});
