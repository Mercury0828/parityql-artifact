# FREEZE.md

The method evaluated in the paper (version v20) was frozen at commit 446670c of the development repository before its
confirmation run on the 76 benchmark cells. `pql/split_guard.py` refuses to read the sealed and reserve data unless
this file exists; its presence here unlocks them for reproduction.
