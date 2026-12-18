"""``prepare_iteration`` runs the alternation repair, which merges adjacent user rows in place
(after a compaction the role=user summary sits next to the protected first user message). The
index recorded at turn start then points past this turn's user row; hosts that settle the
transcript by that index (WebUI) write the current turn to the FRONT of the context. The
iteration prep must hand back a re-anchored index and mirror it into the persist override."""


def _agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from run_agent import AIAgent
    from persistence_assembly import open_persistence, profile_scope

    return AIAgent(persistence=open_persistence(profile_scope(home=tmp_path)),
                   model="test-model", provider="openai-compat", api_key="test",
                   base_url="http://127.0.0.1:1/v1", max_iterations=4,
                   quiet_mode=True, skip_context_files=True, skip_memory=True)


def test_prepare_iteration_reanchors_after_the_repair_merges_rows(tmp_path, monkeypatch):
    from agent.turn_context import _reset_per_turn_agent_state
    from agent.turn_iteration_prep import prepare_iteration

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        messages = [
            {"role": "assistant", "content": "**Context snapshot**"},
            {"role": "user", "content": "compaction summary written as a user row"},
            {"role": "user", "content": "first protected user message"},
            {"role": "assistant", "content": "ok",
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
            {"role": "user", "content": "NEW question"},
        ]
        recorded_idx = len(messages) - 1  # what run_conversation records at turn start
        prep = prepare_iteration(
            agent, messages=messages, api_call_count=1,
            user_message="NEW question", current_turn_user_idx=recorded_idx,
        )
        assert prep.action == "fallthrough"
        assert len(prep.messages) < len(messages) + 1 and recorded_idx >= len(prep.messages)
        assert prep.messages[prep.current_turn_user_idx]["content"] == "NEW question"
        assert agent._persist_user_message_idx == prep.current_turn_user_idx
    finally:
        agent._session_db.close()


def test_prepare_iteration_anchors_merged_synthetic_and_user_tail_not_older_human_row(tmp_path, monkeypatch):
    """When alternation repair merges this turn into a dangling synthetic user row
    (e.g. a background-process completion notice), re-anchoring must land on that merged
    tail row — never drift backward onto an earlier historical human message, which would
    let _apply_persist_user_message_override corrupt the pre-turn history prefix."""
    from agent.turn_context import _reset_per_turn_agent_state, export_current_turn_boundary
    from agent.turn_iteration_prep import prepare_iteration
    from session_rules.results import compact_result

    agent = _agent(tmp_path, monkeypatch)
    try:
        _reset_per_turn_agent_state(agent)
        agent._persist_user_message_override = "how do I connect?"
        agent._current_turn_id = "s:t:merged-tail"
        wrapped_user_message = "[Workspace::v1: /tmp] how do I connect?"
        bg_notice = "[IMPORTANT: Background process proc_abc completed (exit_code=0).\nCommand: echo ok]"
        messages = [
            # The same prompt asked in an earlier turn: identical historical text.
            {"role": "user", "content": wrapped_user_message},
            {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": bg_notice},
            {"role": "user", "content": wrapped_user_message},
        ]
        recorded_idx = len(messages) - 1
        prep = prepare_iteration(
            agent,
            messages=messages,
            api_call_count=1,
            user_message=wrapped_user_message,
            current_turn_user_idx=recorded_idx,
        )
        assert prep.action == "fallthrough"
        assert prep.current_turn_user_idx == 2
        assert agent._persist_user_message_idx == 2

        # A subsequent iteration in the same turn must keep the anchor without drifting back, even
        # after a stop gate appended its in-turn note as a plain user row (apply_stop_gates).
        prep.messages.append({"role": "assistant", "content": "draft"})
        lsp_note = ("[System note: the language server reported problems in files you edited this turn, after "
                "those tool results had returned. Fix them if they are real, then give your final answer.]\n\n"
                "app.py:1: error")
        prep.messages.append({"role": "user", "content": lsp_note})
        prep2 = prepare_iteration(
            agent,
            messages=prep.messages,
            api_call_count=2,
            user_message=wrapped_user_message,
            current_turn_user_idx=prep.current_turn_user_idx,
        )
        assert prep2.current_turn_user_idx == 2
        assert agent._persist_user_message_idx == 2

        # Production order: the turn closes (final reply + persist override) BEFORE the result
        # envelope is exported and compacted. The override rewrites ONLY the absorbed tail on
        # row 2; historical row 0 keeps its identical text.
        from agent.turn_finalizer import _close_transcript_tail

        _close_transcript_tail(agent, prep2.messages, "use ssh", False, False)
        assert prep2.messages[0]["content"] == wrapped_user_message
        assert prep2.messages[2]["content"] == f"{bg_notice}\n\nhow do I connect?"

        # Row 0 is now the only verbatim copy of the prompt, but it is history: the export fails
        # closed instead of naming it, and compact_result (the store's projection, keyed on the
        # request text) keeps only this turn's rows.
        exported = export_current_turn_boundary(agent, {"messages": prep2.messages}, wrapped_user_message)
        assert "current_turn_user_idx" not in exported
        compacted = compact_result({"result": exported}, user_message="how do I connect?")
        assert [m.get("content") for m in compacted["result"]["messages"]] == [
            "draft", lsp_note, "use ssh"]
    finally:
        agent._session_db.close()


def test_async_completion_merged_after_a_model_switch_marker_stays_the_turn_anchor():
    """#140650: repair merges a model-switch marker and the async-delegation completion that
    opened this turn; both re-anchor helpers must keep the merged row, with or without an
    older human request before it (main fell back to that request, or to -1 without one)."""
    from agent.agent_runtime_helpers import repair_message_sequence
    from agent.turn_context_compaction import _reanchor
    from session_rules.results import reanchor_current_turn_user_idx as result_reanchor

    completion = "[ASYNC DELEGATION BATCH COMPLETE — deleg_current]\nResult: done."
    for history in ([{"role": "user", "content": "older human request"}, {"role": "assistant", "content": "waiting"}], []):
        messages = [*history,
                    {"role": "user", "content": "[System: The active model for this chat has changed.]",
                     "display_kind": "model_switch"},
                    {"role": "user", "content": completion, "display_kind": "async_delegation_complete"}]
        assert repair_message_sequence(None, messages) == 1
        merged = len(history)
        owner = type("Owner", (), {"_persist_user_message_idx": merged + 1})()
        assert _reanchor(owner, messages, completion) == merged
        assert owner._persist_user_message_idx == merged
        assert result_reanchor(messages, completion) == merged

    # Turn-start compaction folds the live todo snapshot AFTER this turn's row (#140650's second
    # trigger). That row stays the anchor, and an older merge of the same text (a notice + the same
    # prompt last time) never outranks it.
    from agent.conversation_compression import _fold_todo_snapshot
    from agent.turn_iteration_prep import _anchors_current_turn
    from session_rules import turns
    from tools import todo_tool
    from tools.todo_tool import TodoStore

    store = TodoStore()
    store.write([{"id": "1", "content": "step", "status": "pending"}])
    notice = "[IMPORTANT: Background process proc_a completed normally (exit code 0).]"
    prompt = "continue"
    for current, history, kind in (
        (prompt, [{"role": "user", "content": notice}, {"role": "user", "content": prompt}], {}),
        (completion, [{"role": "user", "content": "older human request"}], {"display_kind": "internal_notification"}),
    ):
        messages = [*history, {"role": "assistant", "content": "old reply"}, {"role": "user", "content": current, **kind}]
        repair_message_sequence(None, messages)
        _fold_todo_snapshot(type("Agent", (), {"_todo_store": store})(), messages)
        last = len(messages) - 1
        assert messages[last]["content"].startswith(current + "\n\n" + todo_tool.TODO_INJECTION_HEADER)
        owner = type("Owner", (), {"_persist_user_message_idx": last})()
        assert _reanchor(owner, messages, current) == last == owner._persist_user_message_idx
        assert result_reanchor(messages, current) == last
        assert _anchors_current_turn(messages, last, current) and not _anchors_current_turn(messages, 0, current)
    assert (turns.TODO_INJECTION_HEADER, turns.TODO_INJECTION_FOOTER) == (
        todo_tool.TODO_INJECTION_HEADER, todo_tool.TODO_INJECTION_FOOTER)
