"""Multi-grammar pytest suite for the Incremental EBNF/CFG Engine."""

from __future__ import annotations

import pytest

from exact_smc.abi import EsmcError
from exact_smc.grammar import EBNFGrammar
from exact_smc.semantic import PersistentEnv


def test_ebnf_json_sql_mcp_expr() -> None:
    vocab = ["{", "}", "\"", "search", "shell", "SELECT", "x", ";", "+", "1"]
    ebnf = 'call ::= "{" "\\"" @tool "\\"" "}" ;'
    with PersistentEnv() as env:
        env.allow_tool("search")
        with EBNFGrammar(ebnf, vocab) as g, g.new_state(env) as st:
            st.advance(0)
            st.advance(2)
            with st.fork() as branch:
                with pytest.raises(EsmcError):
                    branch.advance(4)
                branch.advance(3)
                branch.advance(2)
                branch.advance(1)
                assert branch.is_complete
            assert not st.is_complete

    sql_ebnf = 'q ::= "SELECT" "x" ";" ;'
    with EBNFGrammar(sql_ebnf, vocab) as g, g.new_state() as st:
        st.advance(5)
        st.advance(6)
        st.advance(7)
        assert st.is_complete
