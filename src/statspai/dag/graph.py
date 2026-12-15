"""
Causal DAG declaration and analysis.

Provides the :class:`DAG` class for declaring causal structures and
computing identification-relevant quantities:

- **Backdoor / frontdoor adjustment sets** (Pearl's criteria)
- **Path enumeration** — all paths, backdoor paths, causal paths
- **Path classification** — open / closed given a conditioning set
- **Variable role detection** — confounder, mediator, collider, bad control
- **Collider detection** and **d-separation** queries
- **Interventional ``do()`` graphs**
- **Ancestors / descendants / paths** traversal
- **Classic textbook DAGs** (Cunningham *Mixtape* ch. 3)
- **ASCII and matplotlib visualisation**

Modelled after R's ``dagitty`` — no external graph library required.

References
----------
Pearl, J. (2009). *Causality*. Cambridge University Press.
Greenland, S., Pearl, J. and Robins, J.M. (1999).
"Causal Diagrams for Epidemiologic Research." *Epidemiology*, 10(1), 37-48.
Cunningham, S. (2021). *Causal Inference: The Mixtape*. Yale University Press.
"""

from __future__ import annotations

import re
from itertools import combinations
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple, Union

if TYPE_CHECKING:
    import pandas as pd


class DAG:
    """
    A directed acyclic graph for causal reasoning.

    Parameters
    ----------
    spec : str
        Edge specification.  Supported formats:

        - ``"X -> Y; Z -> X; Z -> Y"``  (semicolon-separated)
        - ``"X -> Y\\n Z -> X\\n Z -> Y"``  (newline-separated)
        - ``"X -> Y, Z -> X, Z -> Y"``  (comma-separated)
        - Arrows may point either way and chain: ``"X <- Z -> Y"``.
        - Bidirected (latent common cause): ``"X <-> Y"`` adds a latent
          node ``_L_X_Y`` with edges to both X and Y.
        - A named node is declared unobserved with ``"F [latent]"`` (the
          dagitty spelling) or through ``latent=``.
        - A name on its own declares a node with no edges.
        - Names may be quoted, which is how a name containing ``;`` or
          ``,`` is written: ``'"Won Items" -> "In-game Purchases"'``.
        - A Graphviz or dagitty wrapper is read as its body:
          ``'digraph { "A" -> "B"; }'``, ``"dag { A -> B }"``; so are
          groups, ``"{A B} -> C"``. Attribute lists other than
          ``[latent]`` are ignored.

        A statement that is none of these, an undirected edge ``X -- Y``
        or a cycle raises instead of being skipped.
    latent : iterable of str, optional
        Names of unobserved nodes. They take part in every path, but are
        never offered as adjustment variables, and identification treats
        them as unmeasured.

    Examples
    --------
    >>> import statspai as sp
    >>> g = sp.DAG('Z -> X; Z -> Y; X -> Y')
    >>> g.adjustment_sets('X', 'Y')
    [{'Z'}]

    >>> g = sp.DAG('X -> M -> Y; X -> Y; U <-> Y')
    >>> sorted(g.nodes)
    ['M', 'U', 'X', 'Y', '_L_U_Y']
    """

    def __init__(self, spec: str = "", latent: Optional[Iterable[str]] = None):
        self._edges: Dict[str, Set[str]] = {}  # parent -> set of children
        self._nodes: Set[str] = set()
        self._latent: Set[str] = set()

        if spec:
            self._parse(spec)
            if not self._is_acyclic():
                from ..exceptions import MethodIncompatibility

                raise MethodIncompatibility(
                    "dag: the specification contains a directed cycle; a "
                    "causal DAG must be acyclic.",
                    recovery_hint=(
                        "Feedback over time is drawn by indexing the nodes: "
                        "'X0 -> Y1 -> X2'."
                    ),
                    diagnostics={"edges": self.edges},
                )
        if latent is not None:
            self.set_latent(*([latent] if isinstance(latent, str) else latent))

    # ------------------------------------------------------------------ #
    #  Construction
    # ------------------------------------------------------------------ #

    def add_node(self, name: str) -> "DAG":
        self._nodes.add(name)
        return self

    def add_edge(self, parent: str, child: str) -> "DAG":
        """Add ``parent -> child``; an edge that closes a cycle raises."""
        if parent == child or (
            parent in self._nodes
            and child in self._nodes
            and parent in self.descendants(child)
        ):
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"dag: adding {parent!r} -> {child!r} would create a directed "
                "cycle; a causal DAG must be acyclic.",
                recovery_hint=(
                    "Feedback over time is drawn by indexing the nodes: "
                    "'X0 -> Y1 -> X2'."
                ),
                diagnostics={"edge": (parent, child)},
            )
        return self._link(parent, child)

    def _link(self, parent: str, child: str) -> "DAG":
        """``parent -> child`` without the cycle check, for callers that
        copy edges of a graph already known to be acyclic (or, like the
        parser and :meth:`equivalent_dags`, check acyclicity afterwards)."""
        self._nodes.update([parent, child])
        self._edges.setdefault(parent, set()).add(child)
        return self

    def add_bidirected(self, a: str, b: str) -> "DAG":
        """Add a latent common cause of *a* and *b*.

        The latent is named ``_L_<a>_<b>``. When that name is already taken
        by a node that is not the latent of this same pair (``A_B <-> C``
        and ``A <-> B_C`` both spell ``_L_A_B_C``), a numeric suffix keeps
        the two latents apart.
        """
        base = f"_L_{a}_{b}"
        latent, k = base, 2
        while latent in self._nodes:
            if self.children(latent) == {a, b} and not self.parents(latent):
                return self
            latent, k = f"{base}_{k}", k + 1
        self._link(latent, a)
        self._link(latent, b)
        return self

    def _require_nodes(self, function: str, *names: Any) -> None:
        """Raise when a queried name is not a node of the graph."""
        flat: List[str] = []
        for name in names:
            if name is None:
                continue
            if isinstance(name, str):
                flat.append(name)
            else:
                flat.extend(name)
        missing = sorted({str(n) for n in flat if n not in self._nodes})
        if missing:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"{function}: {missing} not a node of the DAG.",
                recovery_hint=f"Nodes: {sorted(self._nodes)}.",
                diagnostics={"missing": missing},
            )

    def set_latent(self, *names: str) -> "DAG":
        """Declare nodes as unobserved."""
        missing = [n for n in names if n not in self._nodes]
        if missing:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"dag: cannot declare {missing} latent; not in the graph.",
                recovery_hint=f"Nodes are {sorted(self._nodes)}.",
            )
        self._latent.update(names)
        return self

    @property
    def nodes(self) -> Set[str]:
        return set(self._nodes)

    @property
    def latent_nodes(self) -> Set[str]:
        """Unobserved nodes: declared ones and the ``_L_*`` of ``<->``."""
        return {n for n in self._nodes if n.startswith("_L_") or n in self._latent}

    @property
    def observed_nodes(self) -> Set[str]:
        """Nodes that are not latent."""
        return self._nodes - self.latent_nodes

    @property
    def edges(self) -> List[Tuple[str, str]]:
        # Sorted: the children are a set, whose order follows the string
        # hash and so changed between Python processes.
        return sorted(
            ((p, c) for p, children in self._edges.items() for c in children),
            key=lambda e: (str(e[0]), str(e[1])),
        )

    # ------------------------------------------------------------------ #
    #  Graph queries
    # ------------------------------------------------------------------ #

    def parents(self, node: str) -> Set[str]:
        return {p for p, children in self._edges.items() if node in children}

    def children(self, node: str) -> Set[str]:
        return set(self._edges.get(node, set()))

    def ancestors(self, node: str) -> Set[str]:
        """All ancestors of *node* (not including *node* itself)."""
        visited: Set[str] = set()
        stack = list(self.parents(node))
        while stack:
            n = stack.pop()
            if n not in visited:
                visited.add(n)
                stack.extend(self.parents(n))
        return visited

    def descendants(self, node: str) -> Set[str]:
        """All descendants of *node*."""
        visited: Set[str] = set()
        stack = list(self.children(node))
        while stack:
            n = stack.pop()
            if n not in visited:
                visited.add(n)
                stack.extend(self.children(n))
        return visited

    def is_ancestor(self, node: str, of: str) -> bool:
        return node in self.ancestors(of)

    def is_collider(self, node: str, path: List[str]) -> bool:
        """
        Check if *node* is a collider on *path*.

        A node is a collider on a path if both its neighbours on the
        path are parents of it (arrows point into it: ``→ node ←``).
        """
        if node not in path:
            return False
        idx = path.index(node)
        if idx == 0 or idx == len(path) - 1:
            return False
        prev_node = path[idx - 1]
        next_node = path[idx + 1]
        return node in self.children(prev_node) and node in self.children(next_node)

    # ------------------------------------------------------------------ #
    #  Path enumeration
    # ------------------------------------------------------------------ #

    def all_paths(
        self,
        x: str,
        y: str,
        *,
        directed_only: bool = False,
    ) -> List[List[str]]:
        """
        Enumerate all simple paths between *x* and *y*.

        Parameters
        ----------
        x, y : str
            Start and end nodes.
        directed_only : bool
            If True, only follow directed edges parent→child.
            If False (default), traverse edges in either direction
            (needed for finding backdoor paths).

        Returns
        -------
        list of list of str
            Each inner list is an ordered path from *x* to *y*.
        """
        self._require_nodes("all_paths", x, y)
        results: List[List[str]] = []
        self._find_paths(x, y, [x], set(), results, directed_only)
        return results

    def _find_paths(
        self,
        current: str,
        target: str,
        path: List[str],
        visited: Set[str],
        results: List[List[str]],
        directed_only: bool,
    ) -> None:
        if current == target and len(path) > 1:
            results.append(list(path))
            return
        visited = visited | {current}
        neighbours: Set[str]
        if directed_only:
            neighbours = self.children(current)
        else:
            neighbours = self.children(current) | self.parents(current)
        for nb in sorted(neighbours):
            if nb not in visited:
                path.append(nb)
                self._find_paths(
                    nb,
                    target,
                    path,
                    visited,
                    results,
                    directed_only,
                )
                path.pop()

    def causal_paths(self, exposure: str, outcome: str) -> List[List[str]]:
        """
        All directed (causal) paths from *exposure* to *outcome*.

        These are the paths through which the treatment *actually causes*
        changes in the outcome.
        """
        return self.all_paths(exposure, outcome, directed_only=True)

    def backdoor_paths(self, exposure: str, outcome: str) -> List[List[str]]:
        """
        All backdoor paths from *exposure* to *outcome*.

        A backdoor path is a path that starts with an arrow *into* the
        exposure (``exposure <- ...``). A path that leaves the exposure
        along an arrow and is not directed all the way, such as
        ``X -> M -> C <- Y``, is neither causal nor backdoor: it is closed
        at its collider until something on or below the collider is
        conditioned on. :meth:`noncausal_paths` returns both kinds.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X; Z -> Y; X -> M -> C; Y -> C')
        >>> g.backdoor_paths('X', 'Y')
        [['X', 'Z', 'Y']]
        >>> g.noncausal_paths('X', 'Y') == [['X', 'Z', 'Y'], ['X', 'M', 'C', 'Y']]
        True
        """
        parents_x = self.parents(exposure)
        return [p for p in self.noncausal_paths(exposure, outcome) if p[1] in parents_x]

    def noncausal_paths(self, exposure: str, outcome: str) -> List[List[str]]:
        """
        Every path from *exposure* to *outcome* that is not directed from
        one to the other: the backdoor paths, then the paths that leave
        the exposure along an arrow and meet a collider.
        """
        causal_p = set(tuple(p) for p in self.causal_paths(exposure, outcome))
        rest = [
            p for p in self.all_paths(exposure, outcome) if tuple(p) not in causal_p
        ]
        parents_x = self.parents(exposure)
        return sorted(rest, key=lambda p: (p[1] not in parents_x, len(p), p))

    def format_path(self, path: List[str]) -> str:
        """
        Write a path with its arrows: ``'X <- Z -> Y'``.

        Examples
        --------
        >>> import statspai as sp
        >>> sp.dag('Z -> X; Z -> Y').format_path(['X', 'Z', 'Y'])
        'X <- Z -> Y'
        """
        out = [str(path[0])]
        for a, b in zip(path[:-1], path[1:]):
            out.append("->" if b in self.children(a) else "<-")
            out.append(str(b))
        return " ".join(out)

    def is_path_open(
        self,
        path: List[str],
        conditioned: Optional[Set[str]] = None,
    ) -> bool:
        """
        Check if a path is open (active) given a conditioning set.

        Rules (Pearl 2009):
        - A non-collider on the path blocks if conditioned on.
        - A collider on the path blocks *unless* it or a descendant is
          conditioned on.
        """
        conditioned = conditioned or set()
        cond_ancestors: Set[str] = set()
        for c in conditioned:
            cond_ancestors |= self.ancestors(c)
            cond_ancestors.add(c)

        for i in range(1, len(path) - 1):
            node = path[i]
            prev_node = path[i - 1]
            next_node = path[i + 1]
            is_coll = node in self.children(prev_node) and node in self.children(
                next_node
            )
            if is_coll:
                # Collider: path blocked unless node/descendant is conditioned.
                if node not in cond_ancestors:
                    return False
            else:
                # Non-collider: path blocked if conditioned on
                if node in conditioned:
                    return False
        return True

    def path_status(
        self,
        exposure: str,
        outcome: str,
        conditioned: Optional[Set[str]] = None,
    ) -> List[dict]:
        """
        Classify every path between *exposure* and *outcome*.

        Returns
        -------
        list of dict
            Each dict has keys ``'path'``, ``'type'``, ``'open'`` (bool
            given the conditioning set) and ``'arrows'`` (the path written
            with its arrows). ``'type'`` is ``'causal'`` for a directed
            path, ``'backdoor'`` for a path that enters the exposure
            through an arrowhead, and ``'noncausal'`` for the rest: paths
            that leave the exposure along an arrow and meet a collider.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X; Z -> Y; X -> Y')
        >>> status = g.path_status('X', 'Y')
        >>> sorted((s['type'], s['path'], s['open']) for s in status)
        [('backdoor', ['X', 'Z', 'Y'], True), ('causal', ['X', 'Y'], True)]
        >>> status = g.path_status('X', 'Y', conditioned={'Z'})
        >>> sorted((s['type'], s['path'], s['open']) for s in status)
        [('backdoor', ['X', 'Z', 'Y'], False), ('causal', ['X', 'Y'], True)]
        """
        conditioned = conditioned or set()
        causal_set = {tuple(p) for p in self.causal_paths(exposure, outcome)}
        parents_x = self.parents(exposure)
        all_p = self.all_paths(exposure, outcome)
        result = []
        for p in all_p:
            if tuple(p) in causal_set:
                ptype = "causal"
            elif p[1] in parents_x:
                ptype = "backdoor"
            else:
                ptype = "noncausal"
            result.append(
                {
                    "path": p,
                    "type": ptype,
                    "open": self.is_path_open(p, conditioned),
                    "arrows": self.format_path(p),
                }
            )
        return result

    # ------------------------------------------------------------------ #
    #  Variable role classification
    # ------------------------------------------------------------------ #

    def classify_variable(
        self,
        node: str,
        exposure: str,
        outcome: str,
    ) -> Set[str]:
        """
        Classify the role(s) of *node* relative to *exposure* → *outcome*.

        Returns a set that may include:
        ``'confounder'``, ``'mediator'``, ``'collider'``,
        ``'instrument'``, ``'ancestor_of_treatment'``,
        ``'ancestor_of_outcome'``.

        A ``'confounder'`` lies on a backdoor path that has no collider,
        so the path carries association until something on it is adjusted
        for. A ``'collider'`` is one on any path that is not causal. A
        mediator is not a confounder for sitting on a path such as
        ``X -> M -> C <- Y``, which does not enter the exposure.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X; Z -> Y; X -> Y')
        >>> sorted(g.classify_variable('Z', 'X', 'Y'))
        ['ancestor_of_outcome', 'ancestor_of_treatment', 'confounder']
        """
        self._require_nodes("classify_variable", node, exposure, outcome)
        roles: Set[str] = set()
        if node == exposure or node == outcome:
            return roles

        # Ancestor relationships
        if node in self.ancestors(exposure):
            roles.add("ancestor_of_treatment")
        if node in self.ancestors(outcome):
            roles.add("ancestor_of_outcome")

        # On a causal path? → mediator
        for p in self.causal_paths(exposure, outcome):
            if node in p and node != exposure and node != outcome:
                roles.add("mediator")

        # Collider on a non-causal path; confounder when on a backdoor
        # path that no collider closes.
        parents_x = self.parents(exposure)
        for p in self.noncausal_paths(exposure, outcome):
            if node in p:
                idx = p.index(node)
                if 0 < idx < len(p) - 1:
                    prev_n, next_n = p[idx - 1], p[idx + 1]
                    is_coll = node in self.children(prev_n) and node in self.children(
                        next_n
                    )
                    if is_coll:
                        roles.add("collider")
                    elif p[1] in parents_x and self.is_path_open(p):
                        roles.add("confounder")

        # Instrument: causes exposure, with no open path to outcome once the
        # exposure's outgoing arrows are removed. A valid instrument is usually
        # an ancestor of the outcome through exposure, so do not reject merely
        # because ``node in ancestors(outcome)``.
        if node in self.ancestors(exposure):
            # Check: after deleting causal arrows out of exposure, is node
            # d-separated from outcome?
            modified = DAG()
            for n in self._nodes:
                modified.add_node(n)
            for parent, children in self._edges.items():
                for child in children:
                    if parent != exposure:
                        modified._link(parent, child)
            if modified.d_separated(node, outcome):
                roles.add("instrument")

        return roles

    def bad_controls(self, exposure: str, outcome: str) -> dict:
        """
        Identify variables that should **not** be conditioned on.

        Returns a dict mapping variable names to the reason they are bad
        controls.  Based on Cinelli, Forney & Pearl (2022) and the "bad
        controls" discussion in Cunningham (2021, ch. 3).

        Categories of bad controls:

        - **descendant_of_treatment**: conditioning on a descendant of
          exposure blocks part of the causal effect (over-control bias).
        - **collider**: conditioning opens a previously closed backdoor
          path (collider bias / selection bias).
        - **mediator**: conditioning on a mediator blocks the indirect
          causal effect (over-control / mediation bias).
        - **M-bias**: conditioning on a pre-treatment variable that is
          a collider on a backdoor path, opening a non-causal path.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('D -> O -> Y; A -> O; A -> Y; D -> Y')
        >>> bad = g.bad_controls('D', 'Y')
        >>> list(bad)
        ['O']
        >>> [reason.split(' — ')[0] for reason in bad['O']]
        ['mediator', 'collider']
        """
        self._require_nodes("bad_controls", exposure, outcome)
        warnings: dict = {}
        descendants_x = self.descendants(exposure)
        observed = self.observed_nodes - {exposure, outcome}

        for v in sorted(observed, key=str):
            reasons = []

            # 1. Descendant of treatment (not mediator)
            if v in descendants_x:
                on_causal = any(v in p for p in self.causal_paths(exposure, outcome))
                if on_causal:
                    reasons.append(
                        "mediator — conditioning blocks indirect causal effect"
                    )
                else:
                    reasons.append(
                        "descendant_of_treatment — biases the causal " "effect estimate"
                    )

            # 2. Collider on a path that is not causal
            for p in self.noncausal_paths(exposure, outcome):
                if v in p:
                    idx = p.index(v)
                    if 0 < idx < len(p) - 1:
                        prev_n, next_n = p[idx - 1], p[idx + 1]
                        is_coll = v in self.children(prev_n) and v in self.children(
                            next_n
                        )
                        if is_coll:
                            reasons.append(
                                "collider — conditioning opens "
                                f"{self.format_path(p)}"
                            )
                            break

            if reasons:
                warnings[v] = reasons

        return warnings

    # ------------------------------------------------------------------ #
    #  Interventional graph (do-operator)
    # ------------------------------------------------------------------ #

    def do(self, intervention: Union[str, Set[str]]) -> "DAG":
        """
        Return the **interventional graph** G_{\\overline{X}}: the graph
        with all incoming edges to the intervention node(s) removed.

        This implements Pearl's *do*-operator at the graphical level.

        Parameters
        ----------
        intervention : str or set of str
            The node(s) being intervened on.

        Returns
        -------
        DAG
            A new DAG with incoming edges to intervention removed.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X -> Y; Z -> Y')
        >>> g_do = g.do('X')
        >>> sorted(g_do.edges)  # Z -> X edge is removed
        [('X', 'Y'), ('Z', 'Y')]
        """
        if isinstance(intervention, str):
            intervention = {intervention}
        self._require_nodes("do", intervention)

        modified = DAG()
        for n in self._nodes:
            modified.add_node(n)
        for parent, children in self._edges.items():
            for child in children:
                if child not in intervention:
                    modified._link(parent, child)
        modified._latent = set(self._latent)
        return modified

    # ------------------------------------------------------------------ #
    #  Frontdoor criterion
    # ------------------------------------------------------------------ #

    def instrumental_variables(
        self, exposure: str, outcome: str, ancestral: bool = True
    ) -> List[Dict[str, Any]]:
        """Instruments for the total effect of ``exposure`` on ``outcome``.

        Each entry is ``{'instrument': z, 'conditioning': [w, ...]}``: ``z``
        is d-connected to the exposure given ``W`` and d-separated from the
        outcome given ``W`` once the first edges of the causal paths are
        removed, with ``W`` free of descendants of the causal paths. By
        default only *ancestral* instruments (``W`` within the ancestors of
        the outcome or the instrument), as R
        ``dagitty::instrumentalVariables`` lists them;
        ``ancestral=False`` adds conditional instruments that need a
        collider in ``W``. See :mod:`statspai.dag.instruments`.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag("i -> x; x -> y; x <-> y; z -> y; z -> i")
        >>> g.instrumental_variables("x", "y")
        [{'instrument': 'i', 'conditioning': ['z']}]
        """
        from .instruments import instrumental_variables

        return instrumental_variables(self, exposure, outcome, ancestral=ancestral)

    def frontdoor_sets(
        self,
        exposure: str,
        outcome: str,
    ) -> List[Set[str]]:
        """
        Find sets satisfying Pearl's **frontdoor criterion**.

        A set M satisfies the frontdoor criterion relative to (X, Y) if:

        1. M intercepts all directed paths from X to Y.
        2. There is no unblocked backdoor path from X to M.
        3. All backdoor paths from M to Y are blocked by X.

        Returns
        -------
        list of set
            Valid frontdoor adjustment sets (possibly empty).

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('U <-> X; U <-> Y; X -> M -> Y')
        >>> g.frontdoor_sets('X', 'Y')
        [{'M'}]
        """
        self._require_nodes("frontdoor_sets", exposure, outcome)
        # Candidates: observed, not exposure, not outcome
        candidates = self.observed_nodes - {exposure, outcome}
        valid: List[Set[str]] = []

        max_size = min(len(candidates), 6)
        candidate_list = sorted(candidates)

        for size in range(1, max_size + 1):
            for combo in combinations(candidate_list, size):
                m_set = set(combo)
                if self._is_valid_frontdoor(exposure, outcome, m_set):
                    valid.append(m_set)
            if valid:
                break  # minimal sets found

        return valid

    def _is_valid_frontdoor(
        self,
        exposure: str,
        outcome: str,
        m_set: Set[str],
    ) -> bool:
        """Check the three frontdoor conditions."""
        # 1. M intercepts all directed (causal) paths from X to Y
        for path in self.causal_paths(exposure, outcome):
            if not any(n in m_set for n in path[1:-1]):
                return False

        # 2. No unblocked backdoor path from X to any node in M
        for m in m_set:
            bd_paths = self.backdoor_paths(exposure, m)
            for p in bd_paths:
                if self.is_path_open(p):
                    return False

        # 3. All backdoor paths from M to Y are blocked by {X}
        for m in m_set:
            bd_paths = self.backdoor_paths(m, outcome)
            for p in bd_paths:
                if self.is_path_open(p, conditioned={exposure}):
                    return False

        return True

    # ------------------------------------------------------------------ #
    #  d-separation
    # ------------------------------------------------------------------ #

    def d_separated(
        self,
        x: str,
        y: str,
        conditioned: Optional[Set[str]] = None,
    ) -> bool:
        """
        Test if *x* and *y* are d-separated given *conditioned*.

        Uses the Bayes-Ball algorithm (Shachter 1998).
        """
        conditioned = conditioned or set()
        self._require_nodes("d_separated", x, y, conditioned)
        # Use reachability via active paths
        reachable = self._active_reachable(x, conditioned)
        return y not in reachable

    def _active_reachable(
        self,
        source: str,
        conditioned: Set[str],
    ) -> Set[str]:
        """Nodes reachable from *source* through active paths."""
        # Ancestors of conditioned set (needed for collider activation)
        cond_ancestors: Set[str] = set()
        for c in conditioned:
            cond_ancestors |= self.ancestors(c)
            cond_ancestors.add(c)

        visited: Set[Tuple[str, str]] = set()  # (node, direction)
        queue: List[Tuple[str, str]] = [(source, "up"), (source, "down")]
        reachable: Set[str] = set()

        while queue:
            node, direction = queue.pop()
            if (node, direction) in visited:
                continue
            visited.add((node, direction))

            if node != source:
                reachable.add(node)

            # Traverse based on direction
            if direction == "up" and node not in conditioned:
                # Going up through a non-conditioned node
                for parent in self.parents(node):
                    queue.append((parent, "up"))
                for child in self.children(node):
                    queue.append((child, "down"))

            elif direction == "down":
                if node not in conditioned:
                    # Non-collider, not conditioned — pass through
                    for child in self.children(node):
                        queue.append((child, "down"))
                if node in cond_ancestors:
                    # Conditioned collider/descendant.
                    for parent in self.parents(node):
                        queue.append((parent, "up"))

        return reachable

    # ------------------------------------------------------------------ #
    #  Adjustment sets
    # ------------------------------------------------------------------ #

    def adjustment_sets(
        self,
        exposure: str,
        outcome: str,
        method: str = "backdoor",
        minimal: bool = True,
    ) -> List[Set[str]]:
        """
        Find valid adjustment sets for estimating the causal effect of
        *exposure* on *outcome*.

        Parameters
        ----------
        exposure, outcome : str
            Treatment and outcome nodes.
        method : str
            ``'backdoor'`` — Pearl's backdoor criterion (default).
        minimal : bool
            If True, return the minimal sufficient adjustment sets: valid
            sets none of whose proper subsets is valid. They need not all
            be the same size; they are the sets R
            ``dagitty::adjustmentSets()`` returns. If False, return every
            valid backdoor set, which excludes all descendants of the
            exposure. R ``dagitty::adjustmentSets(type = "all")`` applies
            the adjustment criterion instead and also lists sets holding
            descendants of the exposure that lie off every causal path
            (``X -> W`` with ``W`` not on a path to the outcome).

        Returns
        -------
        list of set
            Each set is a valid adjustment set (possibly empty). An empty
            list means no set of observed variables satisfies the
            criterion.

        Notes
        -----
        Whether any valid set exists is decided exactly, at any size: if
        one does, the observed non-descendants of the exposure that are
        ancestors of the exposure or the outcome form one
        [@vanderzander2019separators]. Sets of up to six variables are then
        enumerated. When none that small exists, that ancestral set is
        pruned one variable at a time and the result returned, so a graph
        that needs seven or more adjusters gets one irreducible set rather
        than all of them.

        Examples
        --------
        >>> import statspai as sp
        >>> spec = '; '.join(f'Z{i} -> X; Z{i} -> Y' for i in range(8))
        >>> g = sp.dag(spec + '; X -> Y')
        >>> [sorted(s) for s in g.adjustment_sets('X', 'Y')]
        [['Z0', 'Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6', 'Z7']]
        """
        if method != "backdoor":
            raise ValueError(
                "Only 'backdoor' method is currently supported, " f"got {method!r}"
            )
        self._require_nodes("adjustment_sets", exposure, outcome)

        # Candidate nodes: observed and not exposure/outcome/descendant.
        descendants_x = self.descendants(exposure)
        candidates = self.observed_nodes - {exposure, outcome} - descendants_x

        valid_sets: List[Set[str]] = []

        # The exposure's outgoing edges removed, once for every check.
        modified = DAG()
        for n in self._nodes:
            modified.add_node(n)
        for parent, children in self._edges.items():
            for child in children:
                if parent != exposure:
                    modified._link(parent, child)

        def valid(s: Set[str]) -> bool:
            return modified.d_separated(exposure, outcome, s)

        # A separator among the candidates exists iff the ancestral one is.
        ancestral = candidates & (
            modified.ancestors(exposure) | modified.ancestors(outcome)
        )
        if not valid(ancestral):
            return []

        # Enumerate the small sets; larger ones are beyond enumeration.
        max_size = min(len(candidates), 6)
        candidate_list = sorted(candidates)

        for size in range(0, max_size + 1):
            for combo in combinations(candidate_list, size):
                s = set(combo)
                if minimal and any(v <= s for v in valid_sets):
                    # a superset of a valid set is not minimal
                    continue
                if valid(s):
                    valid_sets.append(s)

        if not any(v <= ancestral for v in valid_sets):
            pruned = set(ancestral)
            for v in sorted(ancestral):
                if valid(pruned - {v}):
                    pruned.discard(v)
            if pruned not in valid_sets:
                valid_sets.append(pruned)
            if not minimal and ancestral not in valid_sets:
                valid_sets.append(set(ancestral))

        return valid_sets

    def _is_valid_adjustment(
        self,
        exposure: str,
        outcome: str,
        adj_set: Set[str],
    ) -> bool:
        """Check if adj_set satisfies the backdoor criterion."""
        # Backdoor criterion:
        # 1. No node in adj_set is a descendant of exposure
        # 2. adj_set blocks all backdoor paths from exposure to outcome
        descendants_x = self.descendants(exposure)
        if adj_set & descendants_x:
            return False

        # Check d-separation of X and Y in the manipulated graph
        # (remove all edges out of X, then check d-sep given adj_set)
        return self._d_sep_manipulated(exposure, outcome, adj_set)

    def _d_sep_manipulated(
        self,
        exposure: str,
        outcome: str,
        conditioned: Set[str],
    ) -> bool:
        """d-separation after removing exposure's outgoing edges."""
        # Create a modified DAG without edges from exposure
        modified = DAG()
        for n in self._nodes:
            modified.add_node(n)
        for parent, children in self._edges.items():
            for child in children:
                if parent != exposure:
                    modified._link(parent, child)

        return modified.d_separated(exposure, outcome, conditioned)

    # ------------------------------------------------------------------ #
    #  Latent projection and testable implications
    # ------------------------------------------------------------------ #

    def latent_projection(self) -> "DAG":
        """
        Project the unobserved nodes out of the graph.

        The result has the observed nodes only. It keeps ``a -> b`` when
        the graph has a directed path from ``a`` to ``b`` whose interior
        is unobserved, and adds ``a <-> b`` when ``a`` and ``b`` descend
        from a common unobserved node along paths whose interiors are
        unobserved (Verma and Pearl's projection). Every causal query
        about the observed variables has the same answer in the two
        graphs, which is how :func:`statspai.identify` handles a named
        latent with parents of its own.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('X -> F; F -> D; F -> M; D -> Y', latent=['F'])
        >>> p = g.latent_projection()
        >>> sorted(e for e in p.edges if not e[0].startswith('_L_'))
        [('D', 'Y'), ('X', 'D'), ('X', 'M')]
        >>> sorted(p.latent_nodes)
        ['_L_D_M']
        """
        latent = self.latent_nodes
        observed = self._nodes - latent

        def observed_reach(start: str) -> Set[str]:
            """Observed nodes reached from ``start`` through latents only."""
            out: Set[str] = set()
            seen: Set[str] = set()
            stack = list(self.children(start))
            while stack:
                node = stack.pop()
                if node in observed:
                    out.add(node)
                elif node not in seen:
                    seen.add(node)
                    stack.extend(self.children(node))
            return out

        projected = DAG()
        for node in sorted(observed):
            projected.add_node(node)
        for node in sorted(observed):
            for child in sorted(observed_reach(node)):
                projected._link(node, child)
        pairs: Set[Tuple[str, str]] = set()
        for node in latent:
            reached = sorted(observed_reach(node))
            pairs.update(combinations(reached, 2))
        for a, b in sorted(pairs):
            projected.add_bidirected(a, b)
        return projected

    def implied_independencies(
        self, max_cond: Optional[int] = None
    ) -> List[Tuple[str, str, Set[str]]]:
        """
        Conditional independencies among observed variables that the graph
        implies.

        For every pair of observed, non-adjacent nodes, lists each
        *minimal* set of observed variables that d-separates them (no
        proper subset does). These are the testable implications of the
        graph: if one fails in the data, the graph is wrong. Same list as
        ``dagitty::impliedConditionalIndependencies``.

        Parameters
        ----------
        max_cond : int, optional
            Largest conditioning set to consider. The search is
            exponential in the number of observed nodes; set this on
            graphs with more than about 15 of them.

        Returns
        -------
        list of (x, y, set)
            ``x`` is independent of ``y`` given the set; sorted.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X -> Y')
        >>> g.implied_independencies()
        [('Y', 'Z', {'X'})]
        """
        observed = sorted(self.observed_nodes)
        out: List[Tuple[str, str, Set[str]]] = []
        for a, b in combinations(observed, 2):
            if b in self.children(a) or a in self.children(b):
                continue
            others = [v for v in observed if v not in (a, b)]
            limit = len(others) if max_cond is None else min(max_cond, len(others))
            found: List[Set[str]] = []
            for size in range(limit + 1):
                for combo in combinations(others, size):
                    z = set(combo)
                    if any(prev <= z for prev in found):
                        continue
                    if self.d_separated(a, b, z):
                        found.append(z)
            out.extend((a, b, z) for z in found)
        return out

    def test_implications(
        self,
        data: "pd.DataFrame",
        max_cond: Optional[int] = None,
        test: str = "auto",
    ) -> "pd.DataFrame":
        """
        Test the implied conditional independencies on data.

        A small p-value is evidence against the graph; a large one is not
        evidence for it. With enough data every such test rejects a graph
        that is only approximately right, so read the size of the
        departure next to the p-value.

        Parameters
        ----------
        data : pd.DataFrame
            One column per observed node that appears in an implication.
        max_cond : int, optional
            Passed to :meth:`implied_independencies`.
        test : {'auto', 'fisher-z', 'kci', 'chi-square', 'g-test', 'cressie-read'}
            Default ``'auto'``.

            - ``'fisher-z'``: the partial correlation of ``x`` and ``y``
              given ``Z``, zero under the independence if the relations
              are linear; ``atanh(r) * sqrt(n - |Z| - 3)`` is standard
              normal under the null, as in
              ``dagitty::localTests(type = "cis")``. Numeric columns.
            - ``'kci'``: the kernel conditional independence test
              (:func:`sp.kci_test`), for numeric columns with relations
              of any form.
            - ``'chi-square'``: for categorical columns. Pearson's
              statistic is computed in each stratum of ``Z`` and summed;
              the degrees of freedom are summed likewise, counting in
              each stratum only the levels that occur there. Same as
              ``dagitty::localTests(type = "cis.chisq")`` and
              ``bnlearn::ci.test(test = "x2-adf")``.
            - ``'g-test'``: the likelihood-ratio statistic in place of
              Pearson's (``bnlearn::ci.test(test = "mi-adf")``).
            - ``'cressie-read'``: the power divergence with exponent 2/3.
            - ``'auto'``: ``'chi-square'`` when any column involved is
              not numeric, ``'fisher-z'`` otherwise.

        Returns
        -------
        pd.DataFrame
            One row per implication, with ``x``, ``y``, ``given``,
            ``p_value`` and ``p_holm`` (Holm-adjusted over the
            implications tested). The Fisher z test adds
            ``partial_corr``, the kernel test ``statistic``; the
            categorical tests add ``statistic``,
            ``df`` and ``cramers_v`` (the square root of the statistic
            over ``n`` times the smaller table dimension less one, a
            measure of the departure that does not grow with ``n``). An
            implication no stratum can test has ``df`` zero and a
            missing p-value.

        Examples
        --------
        >>> import numpy as np, pandas as pd, statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> z = rng.normal(size=500)
        >>> x = z + rng.normal(size=500)
        >>> y = x + rng.normal(size=500)
        >>> df = pd.DataFrame({'Z': z, 'X': x, 'Y': y})
        >>> out = sp.dag('Z -> X -> Y').test_implications(df)
        >>> bool(out['p_value'].iloc[0] > 0.05)  # Y _||_ Z | X holds
        True

        Categorical data are tested with the chi-square statistic:

        >>> lab = pd.DataFrame({
        ...     'Z': np.where(z > 0, 'hi', 'lo'),
        ...     'X': np.where(x > 0, 'hi', 'lo'),
        ...     'Y': np.where(y > 0, 'hi', 'lo'),
        ... })
        >>> out = sp.dag('Z -> X -> Y').test_implications(lab)
        >>> list(out.columns)
        ['x', 'y', 'given', 'statistic', 'df', 'cramers_v', 'p_value', 'p_holm']
        """
        import numpy as np
        import pandas as pd
        from pandas.api.types import is_bool_dtype, is_numeric_dtype
        from scipy import stats

        from ..exceptions import ColumnNotFound, MethodIncompatibility
        from ._ci_tests import discrete_ci_test

        tests = ("auto", "fisher-z", "kci", "chi-square", "g-test", "cressie-read")
        if test not in tests:
            raise MethodIncompatibility(
                f"test_implications: test={test!r} is not one of {tests}."
            )

        implications = self.implied_independencies(max_cond=max_cond)
        used = sorted({v for a, b, z in implications for v in (a, b, *z)})
        missing = [c for c in used if c not in data.columns]
        if missing:
            raise ColumnNotFound(
                f"test_implications: columns not in data: {missing}",
                recovery_hint=(
                    "Supply one column per observed node, or declare the "
                    "unmeasured ones with sp.dag(..., latent=[...])."
                ),
                diagnostics={"missing_columns": missing},
            )
        labelled = [
            c for c in used if is_bool_dtype(data[c]) or not is_numeric_dtype(data[c])
        ]
        if test == "auto":
            test = "chi-square" if labelled else "fisher-z"
        numeric_test = test in ("fisher-z", "kci")
        if numeric_test and labelled:
            raise MethodIncompatibility(
                f"test_implications: test={test!r} needs numeric columns; "
                f"{labelled} are not.",
                recovery_hint=(
                    "Use test='chi-square' (the default for such data), or "
                    "code the categories as numbers if they are ordered."
                ),
                diagnostics={"non_numeric_columns": labelled},
            )
        if not numeric_test:
            wide = [c for c in used if c not in labelled and data[c].nunique() > 20]
            if wide:
                raise MethodIncompatibility(
                    f"test_implications: test={test!r} cross-tabulates the "
                    f"columns, and {wide} take more than 20 distinct values.",
                    recovery_hint=(
                        "Bin them first, e.g. pd.qcut(df[col], 3), or use "
                        "test='fisher-z' on numeric data."
                    ),
                    diagnostics={"continuous_columns": wide},
                )

        rows = []
        for a, b, z in implications:
            cols = [a, b, *sorted(z)]
            given = ", ".join(sorted(z))
            if test == "kci":
                from ..causal_discovery.kernel_tests import kci_test

                fit = kci_test(data, a, b, sorted(z) or None)
                rows.append(
                    {
                        "x": a,
                        "y": b,
                        "given": given,
                        "statistic": fit.statistic,
                        "p_value": fit.pvalue,
                    }
                )
                continue
            if test == "fisher-z":
                frame = data[cols].dropna().to_numpy(dtype=float)
                n = frame.shape[0]
                cond = np.column_stack([np.ones(n), frame[:, 2:]])
                ra = (
                    frame[:, 0]
                    - cond @ np.linalg.lstsq(cond, frame[:, 0], rcond=None)[0]
                )
                rb = (
                    frame[:, 1]
                    - cond @ np.linalg.lstsq(cond, frame[:, 1], rcond=None)[0]
                )
                r = float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))
                # Fisher z, as dagitty's localTests(type = "cis") uses
                zstat = np.arctanh(r) * np.sqrt(max(n - len(z) - 3, 1))
                rows.append(
                    {
                        "x": a,
                        "y": b,
                        "given": given,
                        "partial_corr": r,
                        "p_value": float(2 * stats.norm.sf(abs(zstat))),
                    }
                )
                continue

            frame = data[cols].dropna()
            code_a = pd.factorize(frame[a])[0]
            code_b = pd.factorize(frame[b])[0]
            strata = (
                frame.groupby(sorted(z), observed=True).ngroup().to_numpy()
                if z
                else None
            )
            stat, dof, n_used, width = discrete_ci_test(code_a, code_b, strata, test)
            rows.append(
                {
                    "x": a,
                    "y": b,
                    "given": given,
                    "statistic": stat if dof else np.nan,
                    "df": dof,
                    "cramers_v": (
                        float(np.sqrt(stat / (n_used * width))) if dof else np.nan
                    ),
                    "p_value": float(stats.chi2.sf(stat, dof)) if dof else np.nan,
                }
            )

        middle = {"fisher-z": ["partial_corr"], "kci": ["statistic"]}.get(
            test, ["statistic", "df", "cramers_v"]
        )
        out = pd.DataFrame(rows, columns=["x", "y", "given", *middle, "p_value"])
        holm = np.full(len(out), np.nan)
        p = out["p_value"].to_numpy(dtype=float)
        tested = np.flatnonzero(~np.isnan(p))
        if len(tested):
            order = tested[np.argsort(p[tested])]
            adj = np.maximum.accumulate(p[order] * (len(order) - np.arange(len(order))))
            holm[order] = np.minimum(adj, 1.0)
        out["p_holm"] = holm
        return out

    # ------------------------------------------------------------------ #
    #  Visualization
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    #  Markov equivalence
    # ------------------------------------------------------------------ #

    def _v_structures(self) -> Set[Tuple[str, str, str]]:
        """Colliders ``a -> c <- b`` whose parents are not adjacent."""
        adjacent = {frozenset(e) for e in self.edges}
        out: Set[Tuple[str, str, str]] = set()
        for c in self._nodes:
            for a, b in combinations(sorted(self.parents(c)), 2):
                if frozenset((a, b)) not in adjacent:
                    out.add((a, c, b))
        return out

    def _is_acyclic(self) -> bool:
        indeg = {n: 0 for n in self._nodes}
        for _, c in self.edges:
            indeg[c] += 1
        stack = [n for n, k in indeg.items() if k == 0]
        seen = 0
        while stack:
            n = stack.pop()
            seen += 1
            for c in self._edges.get(n, ()):
                indeg[c] -= 1
                if indeg[c] == 0:
                    stack.append(c)
        return seen == len(self._nodes)

    def equivalent_dags(self, max_edges: int = 20) -> List["DAG"]:
        """Every DAG in the Markov equivalence class of this one.

        Two DAGs imply the same conditional independencies exactly when
        they have the same adjacencies and the same unshielded colliders.
        No data set, however large, can tell the members of the class
        apart, so a causal claim that depends on the
        direction of an edge that flips inside the class rests on
        background knowledge alone.

        Parameters
        ----------
        max_edges : int, default 20
            The search enumerates the ``2 ** n_edges`` orientations of the
            skeleton; graphs with more edges are refused.

        Returns
        -------
        list of DAG
            The members of the class, this graph included, in a
            deterministic order. Latent declarations are carried over.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag("T -> X; T -> Y; X -> Y; Z -> Y")
        >>> len(g.equivalent_dags())
        2
        >>> g.equivalence_class()["undirected"]
        [('T', 'X')]

        See Also
        --------
        equivalence_class : the class as one partially directed graph.
        """
        edges = sorted(tuple(sorted(e)) for e in self.edges)
        if len(edges) > max_edges:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                f"equivalent_dags: {len(edges)} edges means "
                f"2**{len(edges)} orientations to check.",
                recovery_hint="Raise max_edges= if you can afford the "
                "search, or study a subgraph.",
            )
        target = self._v_structures()
        latent = set(self._latent)
        members: List["DAG"] = []
        for mask in range(2 ** len(edges)):
            g = DAG()
            for n in self._nodes:
                g.add_node(n)
            for i, (a, b) in enumerate(edges):
                if mask >> i & 1:
                    g._link(b, a)
                else:
                    g._link(a, b)
            if g._is_acyclic() and g._v_structures() == target:
                g._latent = set(latent)
                members.append(g)
        return members

    def equivalence_class(self, max_edges: int = 20) -> Dict[str, Any]:
        """The Markov equivalence class as a partially directed graph.

        Returns
        -------
        dict
            ``'directed'``: edges ``(parent, child)`` that point the same
            way in every member of the class; ``'undirected'``: edges
            ``(a, b)`` that point either way in some member, i.e. the ones
            the data cannot orient; ``'n_dags'``: size of the class.

        Examples
        --------
        >>> import statspai as sp
        >>> cls = sp.dag("A -> C; B -> C").equivalence_class()
        >>> cls["n_dags"], cls["undirected"]
        (1, [])
        """
        members = self.equivalent_dags(max_edges=max_edges)
        edge_sets = [set(m.edges) for m in members]
        directed = sorted(set.intersection(*edge_sets))
        undirected = sorted(
            {tuple(sorted(e)) for es in edge_sets for e in es if e not in directed}
        )
        return {
            "directed": directed,
            "undirected": undirected,
            "n_dags": len(members),
        }

    def to_ascii(self) -> str:
        """Simple text representation of the DAG."""
        lines = ["DAG:"]
        seen_latent: Set[str] = set()
        for parent in sorted(self._edges.keys()):
            if parent.startswith("_L_"):
                if parent not in seen_latent:
                    seen_latent.add(parent)
                    other_children = sorted(self._edges[parent])
                    if len(other_children) == 2:
                        a, b = other_children
                        lines.append(f"  {a} <-> {b}  (latent: {parent})")
            else:
                for child in sorted(self._edges[parent]):
                    lines.append(f"  {parent} -> {child}")
        return "\n".join(lines)

    def plot(
        self,
        exposure: Optional[str] = None,
        outcome: Optional[str] = None,
        conditioned: Optional[Set[str]] = None,
        positions: Optional[Dict[str, Tuple[float, float]]] = None,
        figsize: Tuple[float, float] = (8, 6),
        seed: int = 42,
        title: Optional[str] = None,
        style: str = "ggdag",
        node_size: float = 0.22,
        font_size: int = 12,
        ax: Any = None,
    ) -> Tuple[Any, Any]:
        """
        Plot the DAG with publication-quality styling.

        When *exposure* and *outcome* are provided, nodes are colour-coded
        by causal role (like R's ``ggdag``):

        - **Exposure**: green
        - **Outcome**: blue
        - **Confounder**: orange
        - **Mediator**: purple
        - **Collider / bad control**: red
        - **Unobserved (latent)**: grey dashed outline
        - **Adjusted / conditioned**: hatched fill

        Bidirected edges (latent common causes) are rendered as curved
        dashed arcs rather than routing through hidden nodes.

        Parameters
        ----------
        exposure, outcome : str, optional
            Treatment and outcome nodes for role colouring.
        conditioned : set of str, optional
            Nodes being conditioned on (shown with hatched fill).
        positions : dict, optional
            ``{node_name: (x, y)}`` for custom layout. If ``None``,
            an automatic topological layout is used.
        figsize : tuple
            Figure size (width, height) in inches.
        seed : int
            Random seed for layout jitter.
        title : str, optional
            Plot title. Auto-generated if exposure/outcome given.
        style : str
            ``'ggdag'`` (default, clean white) or ``'classic'``
            (grey background, smaller nodes).
        node_size : float
            Radius of node circles in data coordinates.
        font_size : int
            Font size for node labels.
        ax : matplotlib Axes, optional
            Axes to draw on. If ``None``, creates a new figure.

        Returns
        -------
        (fig, ax) : matplotlib figure and axes
        """
        try:
            import matplotlib.patches as mpatches
            import matplotlib.pyplot as plt
            import numpy as np
            from matplotlib.patches import FancyArrowPatch
        except ImportError:
            raise ImportError(
                "matplotlib required for DAG plotting: pip install matplotlib"
            )

        conditioned = conditioned or set()

        # --- Positions ---
        if positions is None:
            pos = self._layout(seed)
        else:
            pos = dict(positions)
            # Ensure latent nodes get positions too
            for n in self._nodes:
                if n not in pos and n.startswith("_L_"):
                    children_of_l = sorted(self._edges.get(n, set()))
                    if len(children_of_l) == 2 and all(c in pos for c in children_of_l):
                        c0, c1 = children_of_l
                        mx = (pos[c0][0] + pos[c1][0]) / 2
                        my = (pos[c0][1] + pos[c1][1]) / 2 + 0.8
                        pos[n] = (mx, my)

        # --- Colour mapping ---
        role_colors = {
            "exposure": "#2ca02c",  # green
            "outcome": "#1f77b4",  # blue
            "confounder": "#ff7f0e",  # orange
            "mediator": "#9467bd",  # purple
            "collider": "#d62728",  # red
            "instrument": "#8c564b",  # brown
            "default": "#7f7f7f",  # grey
        }

        node_colors: Dict[str, str] = {}
        node_roles_map: Dict[str, Set[str]] = {}
        if exposure and outcome:
            node_colors[exposure] = role_colors["exposure"]
            node_colors[outcome] = role_colors["outcome"]
            for v in self.observed_nodes - {exposure, outcome}:
                roles = self.classify_variable(v, exposure, outcome)
                node_roles_map[v] = roles
                if "collider" in roles and "mediator" not in roles:
                    node_colors[v] = role_colors["collider"]
                elif "mediator" in roles:
                    node_colors[v] = role_colors["mediator"]
                elif "confounder" in roles:
                    node_colors[v] = role_colors["confounder"]
                elif "instrument" in roles:
                    node_colors[v] = role_colors["instrument"]
                else:
                    node_colors[v] = role_colors["default"]
        else:
            for v in self.observed_nodes:
                node_colors[v] = "#555555"

        # --- Figure ---
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure
        ax.set_aspect("equal")

        if style == "ggdag":
            fig.patch.set_facecolor("white")
            ax.set_facecolor("white")
        else:
            fig.patch.set_facecolor("#f5f5f5")
            ax.set_facecolor("#f5f5f5")

        # --- Collect bidirected pairs ---
        bidirected_pairs: List[Tuple[str, str]] = []
        latent_nodes_to_skip: Set[str] = set()
        for n in self._nodes:
            if n.startswith("_L_"):
                children_of_l = sorted(self._edges.get(n, set()))
                if len(children_of_l) == 2:
                    bidirected_pairs.append((children_of_l[0], children_of_l[1]))
                    latent_nodes_to_skip.add(n)

        # --- Draw directed edges ---
        for parent, child in self.edges:
            if parent in latent_nodes_to_skip:
                continue  # handled as bidirected arc

            x0, y0 = pos[parent]
            x1, y1 = pos[child]

            # Shorten arrow to not overlap with node circles
            dx, dy = x1 - x0, y1 - y0
            dist = np.sqrt(dx**2 + dy**2)
            if dist < 1e-6:
                continue
            ux, uy = dx / dist, dy / dist
            shrink = node_size + 0.04
            sx0 = x0 + ux * shrink
            sy0 = y0 + uy * shrink
            sx1 = x1 - ux * shrink
            sy1 = y1 - uy * shrink

            ax.annotate(
                "",
                xy=(sx1, sy1),
                xytext=(sx0, sy0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#333333",
                    lw=1.8,
                    mutation_scale=16,
                ),
                zorder=2,
            )

        # --- Draw bidirected edges as curved dashed arcs ---
        for a, b in bidirected_pairs:
            if a not in pos or b not in pos:
                continue
            x0, y0 = pos[a]
            x1, y1 = pos[b]

            # Draw quadratic bezier as arc
            arrow = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                connectionstyle=f"arc3,rad={0.4}",
                arrowstyle="<->",
                color="#d62728",
                linestyle="--",
                lw=1.5,
                mutation_scale=14,
                shrinkA=node_size * 52,
                shrinkB=node_size * 52,
                zorder=2,
            )
            ax.add_patch(arrow)

        # --- Draw nodes ---
        for node in sorted(self.observed_nodes):
            if node not in pos:
                continue
            x, y = pos[node]
            color = node_colors.get(node, "#555555")

            # Conditioned nodes get hatched fill
            if node in conditioned:
                facecolor = "#e0e0e0"
                hatch = "///"
                edgecolor = color
                lw = 2.5
            else:
                facecolor = "white"
                hatch = None
                edgecolor = color
                lw = 2.5

            circle = plt.Circle(
                (x, y),
                node_size,
                fill=True,
                facecolor=facecolor,
                edgecolor=edgecolor,
                lw=lw,
                hatch=hatch,
                zorder=5,
            )
            ax.add_patch(circle)
            ax.text(
                x,
                y,
                node,
                ha="center",
                va="center",
                fontsize=font_size,
                fontweight="bold",
                color="#222222",
                zorder=6,
            )

        # --- Legend (when roles are shown) ---
        if exposure and outcome:
            legend_items = [
                mpatches.Patch(
                    facecolor="white",
                    edgecolor=role_colors["exposure"],
                    lw=2,
                    label="Exposure",
                ),
                mpatches.Patch(
                    facecolor="white",
                    edgecolor=role_colors["outcome"],
                    lw=2,
                    label="Outcome",
                ),
            ]
            # Only add roles that are present
            present_roles = set()
            for roles in node_roles_map.values():
                present_roles |= roles
            if "confounder" in present_roles:
                legend_items.append(
                    mpatches.Patch(
                        facecolor="white",
                        edgecolor=role_colors["confounder"],
                        lw=2,
                        label="Confounder",
                    )
                )
            if "mediator" in present_roles:
                legend_items.append(
                    mpatches.Patch(
                        facecolor="white",
                        edgecolor=role_colors["mediator"],
                        lw=2,
                        label="Mediator",
                    )
                )
            if "collider" in present_roles:
                legend_items.append(
                    mpatches.Patch(
                        facecolor="white",
                        edgecolor=role_colors["collider"],
                        lw=2,
                        label="Collider (bad control)",
                    )
                )
            if "instrument" in present_roles:
                legend_items.append(
                    mpatches.Patch(
                        facecolor="white",
                        edgecolor=role_colors["instrument"],
                        lw=2,
                        label="Instrument",
                    )
                )
            if conditioned:
                legend_items.append(
                    mpatches.Patch(
                        facecolor="#e0e0e0",
                        edgecolor="#555555",
                        lw=2,
                        hatch="///",
                        label="Conditioned",
                    )
                )
            if bidirected_pairs:
                legend_items.append(
                    mpatches.FancyArrow(
                        0,
                        0,
                        0.001,
                        0,
                        color="#d62728",
                        width=0.001,
                        label="Unobserved (latent)",
                    )
                )
            ax.legend(
                handles=legend_items,
                loc="best",
                fontsize=9,
                framealpha=0.95,
                edgecolor="#cccccc",
            )

        # --- Title ---
        if title:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        elif exposure and outcome:
            cond_str = ""
            if conditioned:
                cond_str = f" | {', '.join(sorted(conditioned))}"
            ax.set_title(
                f"Causal DAG: {exposure} → {outcome}{cond_str}",
                fontsize=14,
                fontweight="bold",
                pad=12,
            )

        # --- Axis cleanup ---
        xs = [p[0] for n, p in pos.items() if not n.startswith("_L_")]
        ys = [p[1] for n, p in pos.items() if not n.startswith("_L_")]
        if xs and ys:
            margin = node_size + 0.6
            ax.set_xlim(min(xs) - margin, max(xs) + margin)
            ax.set_ylim(min(ys) - margin, max(ys) + margin)
        ax.axis("off")
        plt.tight_layout()
        return fig, ax

    def _layout(self, seed: int = 42) -> Dict[str, Tuple[float, float]]:
        """Topological depth-based layout with lateral spacing."""
        import numpy as np

        rng = np.random.RandomState(seed)

        depth: Dict[str, int] = {}
        for n in self._nodes:
            depth[n] = self._topo_depth(n, depth)

        # Group by depth
        layers: Dict[int, List[str]] = {}
        for n, d in depth.items():
            layers.setdefault(d, []).append(n)

        positions: Dict[str, Tuple[float, float]] = {}
        for d, nodes in layers.items():
            nodes_sorted = sorted(nodes)
            n_in_layer = len(nodes_sorted)
            for i, node in enumerate(nodes_sorted):
                x = (i - (n_in_layer - 1) / 2) * 1.8
                y = -(d * 1.8)
                x += rng.uniform(-0.08, 0.08)
                positions[node] = (x, y)

        return positions

    def _topo_depth(self, node: str, cache: Dict[str, int]) -> int:
        if node in cache:
            return cache[node]
        parents = self.parents(node)
        if not parents:
            cache[node] = 0
        else:
            cache[node] = max(self._topo_depth(p, cache) for p in parents) + 1
        return cache[node]

    # ------------------------------------------------------------------ #
    #  Parsing
    # ------------------------------------------------------------------ #

    def _parse(self, spec: str) -> None:
        """Parse edge specification string."""
        from ..exceptions import MethodIncompatibility

        def fail(statement: str, why: str) -> "MethodIncompatibility":
            return MethodIncompatibility(
                f"dag: cannot read {statement!r}: {why}.",
                recovery_hint=(
                    "Write edges as 'A -> B', 'A <- B' or 'A <-> B', "
                    "separated by ';' or new lines; quote a name that "
                    "contains punctuation."
                ),
                diagnostics={"statement": statement},
            )

        text = spec.strip()
        # Graphviz / dagitty wrapper: 'digraph G { ... }', 'dag { ... }'.
        wrapped = re.fullmatch(
            r"(?:strict\s+)?(?:dag|digraph|graph|pdag|mag)\b[^{]*\{(.*)\}\s*;?",
            text,
            flags=re.S | re.I,
        )
        if wrapped:
            text = wrapped.group(1)

        # Split by semicolons or newlines; by commas only when neither
        # was used. Separators inside quotes or brackets do not count.
        parts = _split_outside(text, ";\n")
        if len(parts) == 1 and "," in text:
            parts = _split_outside(text, ",")

        for part in parts:
            part = part.strip()
            if not part or part.startswith(("#", "//")):
                continue
            # Graphviz attribute statements: 'rankdir=LR', 'node [shape=box]'.
            if re.match(r"(?:node|edge|graph)\s*\[", part, flags=re.I):
                continue
            if "->" not in part and "<-" not in part and "=" in part:
                if re.match(r"[\w.]+\s*=(?![>=])", part):
                    continue

            # Trailing attribute list: 'F [latent]', 'A -> B [label="x"]'.
            attrs = ""
            bracket = re.fullmatch(r"(.*?)\s*\[([^\[\]]*)\]", part, flags=re.S)
            if bracket:
                part, attrs = bracket.group(1).strip(), bracket.group(2)
            is_latent = bool(re.search(r"\b(?:latent|unobserved)\b", attrs, re.I))

            tokens = [t.strip() for t in _split_arrows(part)]
            groups = [_node_group(t) for t in tokens[0::2]]
            if any(not g for g in groups):
                raise fail(part, "an arrow is missing a node on one side")
            for name in (n for g in groups for n in g):
                if re.search(r"--|=>|<=|~>|<~|=", name) or "->" in name:
                    raise fail(part, "only '->', '<-' and '<->' are edges")
            for g in groups:
                for name in g:
                    self.add_node(name)
            if len(groups) == 1 and is_latent:
                self._latent.update(groups[0])
            for left, op, right in zip(groups[:-1], tokens[1::2], groups[1:]):
                for a in left:
                    for b in right:
                        if op == "->":
                            self._link(a, b)
                        elif op == "<-":
                            self._link(b, a)
                        else:
                            self.add_bidirected(a, b)

    def summary(self, exposure: str, outcome: str) -> str:
        """
        Print a rich text summary of the DAG for identification analysis.

        Shows all paths, their status, adjustment sets, bad controls,
        and variable roles — a one-stop diagnostic like ``dagitty``'s
        ``adjustmentSets`` + ``paths``.

        Examples
        --------
        >>> import statspai as sp
        >>> g = sp.dag('Z -> X; Z -> Y; X -> Y')
        >>> text = g.summary('X', 'Y')
        >>> print(text.splitlines()[0])
        DAG Summary: effect of X on Y
        """
        lines = [f"DAG Summary: effect of {exposure} on {outcome}", "=" * 50]

        # Paths
        status = self.path_status(exposure, outcome)
        lines.append(f"\nPaths ({len(status)} total):")
        for s in status:
            open_str = "OPEN" if s["open"] else "CLOSED"
            lines.append(f"  [{s['type']:>9}] {s['arrows']}  ({open_str})")

        # Adjustment sets
        adj = self.adjustment_sets(exposure, outcome)
        lines.append(f"\nBackdoor adjustment sets: {len(adj)} found")
        if adj:
            for a in adj:
                lines.append(f"  {{ {', '.join(sorted(a)) if a else '∅'} }}")
        else:
            lines.append("  ⚠ No valid backdoor adjustment set exists!")

        # Frontdoor sets
        fd = self.frontdoor_sets(exposure, outcome)
        if fd:
            lines.append(f"\nFrontdoor adjustment sets: {len(fd)} found")
            for f in fd:
                lines.append(f"  {{ {', '.join(sorted(f))} }}")

        # Bad controls
        bad = self.bad_controls(exposure, outcome)
        if bad:
            lines.append("\n⚠ Bad controls (do NOT condition on):")
            for v, reasons in bad.items():
                for r in reasons:
                    lines.append(f"  {v}: {r}")

        # Variable roles
        lines.append("\nVariable roles:")
        for v in sorted(self.observed_nodes - {exposure, outcome}):
            roles = self.classify_variable(v, exposure, outcome)
            if roles:
                lines.append(f"  {v}: {', '.join(sorted(roles))}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        obs = self.observed_nodes
        return f"DAG({len(obs)} nodes, {len(self.edges)} edges)"


# ====================================================================== #
#  Convenience function
# ====================================================================== #


def _split_outside(text: str, separators: str) -> List[str]:
    """Split on any of *separators* that is not inside quotes or brackets."""
    parts: List[str] = []
    buf: List[str] = []
    quote = ""
    depth = 0
    for ch in text:
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "\"'`":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth = max(depth - 1, 0)
        elif ch in separators and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _split_arrows(text: str) -> List[str]:
    """``'A -> B <- C'`` to ``['A', '->', 'B', '<-', 'C']``, quotes respected."""
    out: List[str] = []
    buf: List[str] = []
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
            buf.append(ch)
            i += 1
            continue
        if ch in "\"'`":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        for op in ("<->", "->", "<-"):
            if text.startswith(op, i):
                out.extend(["".join(buf), op])
                buf = []
                i += len(op)
                break
        else:
            buf.append(ch)
            i += 1
    out.append("".join(buf))
    return out


def _node_group(token: str) -> List[str]:
    """Names in one side of an arrow: ``'A'``, ``'"A b"'`` or ``'{A B}'``."""
    token = token.strip()
    if token.startswith("{") and token.endswith("}"):
        found = re.findall(r"\"[^\"]*\"|'[^']*'|`[^`]*`|[^\s,{}]+", token[1:-1])
        return [_unquote(t) for t in found if _unquote(t)]
    name = _unquote(token)
    return [name] if name else []


def _unquote(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] == name[-1] and name[0] in "\"'`":
        return name[1:-1].strip()
    return name


def dag(spec: str = "", latent: Optional[Iterable[str]] = None) -> DAG:
    """
    Create a causal DAG from a string specification.

    Parameters
    ----------
    spec : str
        Edge specification. Examples:

        - ``"X -> Y; Z -> X; Z -> Y"``
        - ``"X -> M -> Y; X -> Y"``
        - ``"X <-> Y; Z -> X; Z -> Y"``  (bidirected = latent common cause)
        - ``"F -> X; F -> D; F [latent]"``  (a named unobserved node)
    latent : iterable of str, optional
        Names of unobserved nodes, as an alternative to ``[latent]`` in
        the specification.

    Returns
    -------
    DAG

    Examples
    --------
    >>> import statspai as sp
    >>> g = sp.dag('Z -> X -> Y; Z -> Y')
    >>> g.adjustment_sets('X', 'Y')
    [{'Z'}]

    No valid adjustment set exists with an unobserved confounder:

    >>> g = sp.dag('X -> Y; X <-> Y')
    >>> g.adjustment_sets('X', 'Y')
    []

    A named latent is never offered as an adjustment variable:

    >>> g = sp.dag('D -> Y; X -> D; X -> Y; F -> X; F -> D', latent=['F'])
    >>> g.adjustment_sets('D', 'Y')
    [{'X'}]
    """
    return DAG(spec, latent=latent)


# ====================================================================== #
#  Classic textbook DAGs (Cunningham, Causal Inference: The Mixtape, ch.3)
# ====================================================================== #

_EXAMPLES = {
    "confounding": {
        "spec": "Z -> X; Z -> Y; X -> Y",
        "description": (
            "Simple confounding. Z is a common cause of X and Y. "
            "Condition on Z to close the backdoor path."
        ),
        "exposure": "X",
        "outcome": "Y",
    },
    "collider": {
        "spec": "X -> M; Y -> M",
        "description": (
            "Classic collider structure. X and Y are independent, but "
            "conditioning on M (the collider) opens a spurious path."
        ),
        "exposure": "X",
        "outcome": "Y",
    },
    "mediation": {
        "spec": "X -> M -> Y; X -> Y",
        "description": (
            "Mediation with direct and indirect effects. M mediates part "
            "of the effect of X on Y. Do NOT condition on M to estimate "
            "the total effect."
        ),
        "exposure": "X",
        "outcome": "Y",
    },
    "discrimination": {
        "spec": "D -> O; A -> O; A -> Y; D -> Y; O -> Y",
        "description": (
            "Gender discrimination and occupational sorting "
            "(Cunningham 2021, §3). D = discrimination, O = occupation, "
            "A = ability, Y = earnings. O is a collider on the path "
            "D→O←A→Y. Conditioning on O alone flips the sign of the "
            "discrimination effect."
        ),
        "exposure": "D",
        "outcome": "Y",
    },
    "movie_star": {
        "spec": "Beauty -> Star; Talent -> Star",
        "description": (
            "Beauty–Talent collider (Mixtape §3). In the population, "
            "Beauty and Talent are independent. But restricting to "
            "Stars (conditioning on Star) creates a spurious negative "
            "correlation between Beauty and Talent."
        ),
        "exposure": "Beauty",
        "outcome": "Talent",
    },
    "police": {
        "spec": "D -> M; U -> M; U -> Y; D -> Y; M -> Y",
        "description": (
            "Police use of force (Knox et al. 2020, Mixtape §3). "
            "D = racial discrimination, M = police stop, "
            "U = officer suspicion, Y = use of force. "
            "All administrative data conditions on M (a collider), "
            "opening the spurious path D→M←U→Y."
        ),
        "exposure": "D",
        "outcome": "Y",
    },
    "frontdoor": {
        "spec": "X <-> Y; X -> M -> Y",
        "description": (
            "Frontdoor criterion example. X and Y share an unobserved "
            "confounder (shown as bidirected arc). M fully mediates "
            "X→Y and has no unblocked backdoor from X. The frontdoor "
            "adjustment via M identifies the causal effect."
        ),
        "exposure": "X",
        "outcome": "Y",
    },
    "bad_control_earnings": {
        "spec": ("B -> PE; B -> D; PE -> D; PE -> I; I -> D; I -> Y; D -> Y"),
        "description": (
            "College wage premium with unobserved background (Mixtape §3). "
            "B = unobserved family background, PE = parental education, "
            "I = family income, D = college education, Y = earnings. "
            "Multiple backdoor paths — I alone closes all of them, but "
            "B is unobservable."
        ),
        "exposure": "D",
        "outcome": "Y",
    },
    "m_bias": {
        "spec": "U1 -> X; U1 -> M; U2 -> Y; U2 -> M; X -> Y",
        "description": (
            "M-bias (butterfly bias). U1 and U2 are unobserved. "
            "M is a collider on the path X←U1→M←U2→Y. "
            "Conditioning on M opens this path and creates bias, "
            "even though M looks like a pre-treatment variable."
        ),
        "exposure": "X",
        "outcome": "Y",
    },
}


_EXAMPLE_POSITIONS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "confounding": {"Z": (0, 0), "X": (-1, -1.5), "Y": (1, -1.5)},
    "collider": {"X": (-1.5, 0), "M": (0, -1.5), "Y": (1.5, 0)},
    "mediation": {"X": (-1.5, 0), "M": (0, -1.5), "Y": (1.5, 0)},
    "discrimination": {
        "D": (-1.8, 0),
        "A": (1.8, 0),
        "O": (0, -1.5),
        "Y": (0, -3),
    },
    "movie_star": {
        "Beauty": (-1.5, 0),
        "Talent": (1.5, 0),
        "Star": (0, -1.5),
    },
    "police": {
        "D": (-1.8, 0),
        "U": (1.8, 0),
        "M": (0, -1.5),
        "Y": (0, -3),
    },
    "frontdoor": {"X": (-1.5, 0), "M": (0, -1.5), "Y": (1.5, 0)},
    "bad_control_earnings": {
        "B": (-2, 0),
        "PE": (-0.5, -1.5),
        "I": (1, -1.5),
        "D": (-1, -3),
        "Y": (2, -3),
    },
    "m_bias": {
        "U1": (-1.5, 0),
        "U2": (1.5, 0),
        "M": (0, -1.5),
        "X": (-1.5, -3),
        "Y": (1.5, -3),
    },
}


def dag_examples() -> List[str]:
    """List available classic DAG examples.

    Examples
    --------
    >>> import statspai as sp
    >>> names = sp.dag_examples()
    >>> 'confounding' in names and 'frontdoor' in names
    True
    """
    return sorted(_EXAMPLES.keys())


def dag_example(name: str) -> DAG:
    """
    Load a classic textbook DAG by name.

    Parameters
    ----------
    name : str
        One of: ``'confounding'``, ``'collider'``, ``'mediation'``,
        ``'discrimination'``, ``'movie_star'``, ``'police'``,
        ``'frontdoor'``, ``'bad_control_earnings'``, ``'m_bias'``.

    Returns
    -------
    DAG
        The example DAG. Call ``.summary(exposure, outcome)`` for analysis,
        or ``.plot(exposure, outcome)`` for a ggdag-style visualisation
        with role-coloured nodes.

    Examples
    --------
    >>> import statspai as sp
    >>> g = sp.dag_example('discrimination')
    >>> sorted(g.nodes)
    ['A', 'D', 'O', 'Y']
    >>> print(g.summary('D', 'Y').splitlines()[0])
    DAG Summary: effect of D on Y
    >>> fig, ax = g.plot('D', 'Y')

    >>> g = sp.dag_example('frontdoor')
    >>> pos = sp.dag_example_positions('frontdoor')
    >>> fig, ax = g.plot('X', 'Y', positions=pos)
    """
    if name not in _EXAMPLES:
        avail = ", ".join(sorted(_EXAMPLES.keys()))
        raise ValueError(f"Unknown example '{name}'. Available: {avail}")
    info = _EXAMPLES[name]
    g = DAG(info["spec"])
    g._example_info = info  # type: ignore[attr-defined]
    # Attach hand-tuned positions
    if name in _EXAMPLE_POSITIONS:
        g._positions = _EXAMPLE_POSITIONS[name]  # type: ignore[attr-defined]
    return g


def dag_example_positions(name: str) -> Dict[str, Tuple[float, float]]:
    """Return hand-tuned node positions for a named example DAG.

    The returned ``{node: (x, y)}`` mapping can be passed to
    ``DAG.plot(..., positions=...)`` for a reproducible layout.

    Examples
    --------
    >>> import statspai as sp
    >>> pos = sp.dag_example_positions('frontdoor')
    >>> sorted(pos.keys())
    ['M', 'X', 'Y']
    >>> pos['X']
    (-1.5, 0)
    """
    if name not in _EXAMPLE_POSITIONS:
        avail = ", ".join(sorted(_EXAMPLE_POSITIONS.keys()))
        raise ValueError(f"No hand-tuned positions for '{name}'. Available: {avail}")
    return dict(_EXAMPLE_POSITIONS[name])


# ====================================================================== #
#  Simulations (Cunningham, The Mixtape, ch. 3)
# ====================================================================== #


def dag_simulate(
    name: str,
    n: int = 10000,
    seed: int = 42,
) -> "pd.DataFrame":
    """
    Run a classic DAG simulation from Cunningham (2021, ch. 3).

    Available simulations:

    - ``'discrimination'`` — Gender discrimination / occupational sorting.
      True effect of discrimination on wage is **-1**. Conditioning on
      occupation alone flips the sign (collider bias).
    - ``'movie_star'`` — Beauty–Talent collider. Beauty and Talent are
      independent in the population, but conditioning on Star status
      induces a spurious negative correlation.

    Parameters
    ----------
    name : str
        ``'discrimination'`` or ``'movie_star'``.
    n : int
        Number of observations (default 10000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Simulated dataset.

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.dag_simulate('discrimination')
    >>> df.shape
    (10000, 5)
    >>> import statsmodels.formula.api as smf
    >>> # Biased: wrong sign due to collider
    >>> biased = smf.ols('wage ~ female + occupation', data=df).fit()
    >>> bool(biased.params['female'] > 0)
    True
    >>> # Correct: includes ability
    >>> fit = smf.ols('wage ~ female + occupation + ability', data=df).fit()
    >>> bool(fit.params['female'] < 0)
    True
    """
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)

    if name == "discrimination":
        female = rng.binomial(1, 0.5, size=n)
        ability = rng.standard_normal(n)
        discrimination = female.copy()
        occupation = (
            1 + 2 * ability + 0 * female - 2 * discrimination + rng.standard_normal(n)
        )
        wage = (
            1
            - 1 * discrimination
            + 1 * occupation
            + 2 * ability
            + rng.standard_normal(n)
        )
        return pd.DataFrame(
            {
                "female": female,
                "ability": ability,
                "discrimination": discrimination,
                "occupation": occupation,
                "wage": wage,
            }
        )

    elif name == "movie_star":
        beauty = rng.standard_normal(n)
        talent = rng.standard_normal(n)
        score = beauty + talent
        c85 = np.percentile(score, 85)
        star = (score >= c85).astype(int)
        return pd.DataFrame(
            {
                "beauty": beauty,
                "talent": talent,
                "score": score,
                "star": star,
            }
        )

    else:
        avail = "'discrimination', 'movie_star'"
        raise ValueError(f"Unknown simulation '{name}'. Available: {avail}")
