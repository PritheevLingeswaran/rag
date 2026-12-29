/** "/": opens the first workspace; with none yet, makes one so the app never starts on an empty step. */
import { useEffect, useRef, useState } from "react";
import { Navigate } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { Loader2 } from "lucide-react";
import { api } from "@/lib/api";
import { qk, useWorkspaceList } from "./data";
import { Mark } from "./Mark";
import { AccountButton } from "./Sidebar";
import { Ic } from "./ui";

export function Start() {
  const q = useWorkspaceList();
  const qc = useQueryClient();
  const asked = useRef(false); // effects run twice in StrictMode; one workspace is enough
  const [failed, setFailed] = useState(false);
  const none = q.data?.length === 0 && !q.isFetching && !q.isError;
  useEffect(() => {
    if (!none || asked.current) return;
    asked.current = true;
    api
      .post("/workspaces", { name: "My workspace" })
      .then(() => qc.invalidateQueries({ queryKey: qk.workspaces }))
      .catch(() => setFailed(true));
  }, [none, qc]);

  if (q.data?.length) return <Navigate to={`/w/${q.data[0].id}`} replace />;
  const retry = () => {
    asked.current = false;
    setFailed(false);
    q.refetch();
  };
  return (
    <main className="start">
      <div className="start-acc"><AccountButton mini up={false} /></div>
      {q.isError || failed ? (
        <>
          <Mark size={48} />
          <h1 className="ph1">smart-rag could not be reached</h1>
          <p className="t2">The server did not answer. Check that it is running, then try again.</p>
          <button className="btn lg pri" onClick={retry} disabled={q.isFetching}>Try again</button>
        </>
      ) : (
        <Ic icon={Loader2} big className="spin t3" />
      )}
    </main>
  );
}
