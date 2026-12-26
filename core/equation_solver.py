"""
core/equation_solver.py
------------------------
Converts a recognized LaTeX string into a solved/simplified result using
SymPy.

Flow:
    1. Parse the LaTeX string into a SymPy expression (`parse_latex`, which
       relies on `antlr4-python3-runtime`).
    2. If the expression contains a top-level `=`, treat it as an equation
       and solve for its free symbol(s). If it has no `=`, treat it as a
       bare expression and simplify/evaluate it numerically when possible.
    3. Return a structured, JSON-serializable result, or raise a typed
       `SolverError` with a message that's safe (and useful) to show a user
       -- e.g. "this expression is malformed" rather than a raw traceback.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import sympy
from sympy.parsing.latex import parse_latex

from utils.logger import get_logger

logger = get_logger(__name__)


class SolverError(Exception):
    """Raised when a LaTeX string cannot be parsed or solved."""


@dataclass
class SolveResult:
    original_latex: str
    sympy_input: str
    kind: str                      # "equation" | "expression"
    solutions: List[str] = field(default_factory=list)
    simplified: Optional[str] = None
    numeric_value: Optional[str] = None
    steps: List[str] = field(default_factory=list)


import re

_KNOWN_LATEX_FUNCTIONS = {
    "sin", "cos", "tan", "csc", "sec", "cot",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "ln", "log", "exp", "lim", "max", "min", "det", "gcd",
}


def _unwrap_font_macro(match: re.Match) -> str:
    inner = match.group(1).strip()
    if inner in _KNOWN_LATEX_FUNCTIONS:
        return f"\\{inner}"
    return match.group(1)


def _strip_outer_braces(text: str) -> str:
    cleaned = text.strip()
    while cleaned.startswith("{") and cleaned.endswith("}"):
        depth = 0
        is_wrapped = True
        for i, char in enumerate(cleaned):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            if depth == 0 and i < len(cleaned) - 1:
                is_wrapped = False
                break
        if is_wrapped:
            cleaned = cleaned[1:-1].strip()
        else:
            break
    return cleaned


def _clean_latex_for_parsing(latex: str) -> str:
    """Light normalization to improve parse_latex's success rate."""
    cleaned = latex.strip()
    cleaned = cleaned.strip("$").strip()

    # Strip environment wrappers that trip up SymPy parse_latex
    cleaned = re.sub(r"\\begin\{(?:array|cases|aligned|matrix|pmatrix|bmatrix|gather|subarray)\}(?:\{[^}]*\})?", "", cleaned)
    cleaned = re.sub(r"\\end\{(?:array|cases|aligned|matrix|pmatrix|bmatrix|gather|subarray)\}", "", cleaned)
    cleaned = cleaned.replace("&", "")

    # Strip outer brace/delimiter wrappers like \left\{ ... \right.
    cleaned = re.sub(r"^\s*\\left\s*(?:\\\{|\.)\s*", "", cleaned)
    cleaned = re.sub(r"\s*\\right\s*(?:\\\}|\.)\s*$", "", cleaned)

    # Strip redundant outer enclosing braces
    cleaned = _strip_outer_braces(cleaned)

    # Strip font styling macros like \mathit{...}, \mathrm{...}, \mathbf{...}, \mathcal{...}, \text{...}
    # while preserving leading backslash for standard math functions (e.g. \operatorname{sin} -> \sin).
    cleaned = re.sub(
        r"\\(?:math(?:it|rm|bf|cal|tt|sf|bb)|text|operatorname)\{([^}]*)\}",
        _unwrap_font_macro,
        cleaned,
    )
    # Strip unbracketed old-style TeX font switches like \bf, \it, \rm, \sf, \tt, \cal, \bb
    cleaned = re.sub(r"\\(?:bf|it|rm|sf|tt|cal|bb)(?=[^a-zA-Z]|$)\s*", "", cleaned)

    # Strip accent & arrow wrappers like \stackrel{...}{...}, \overline{...}, \vec{...}, \hat{...}
    cleaned = re.sub(r"\\stackrel\{[^}]*\}\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\(?:overline|vec|hat|bar|tilde)\{([^}]*)\}", r"\1", cleaned)

    replacements = {
        r"\left(": "(",
        r"\right)": ")",
        r"\left[": "[",
        r"\right]": "]",
        r"\left|": "|",
        r"\right|": "|",
        r"\left.": "",
        r"\right.": "",
        r"\cdot": "*",
        r"\times": "*",
    }
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned.strip()


def _generate_solution_steps(
    expr: sympy.Basic,
    solutions: list,
    simplified: Optional[sympy.Basic] = None,
    numeric_value: Optional[str] = None,
) -> List[str]:
    """Generate clear, step-by-step mathematical derivations formatted in LaTeX."""
    steps: List[str] = []
    if isinstance(expr, sympy.Eq):
        free_symbols = sorted(expr.free_symbols, key=lambda s: s.name)
        steps.append(f"\\text{{Given equation: }} {sympy.latex(expr)}")
        if len(free_symbols) == 1:
            var = free_symbols[0]
            diff = sympy.simplify(expr.lhs - expr.rhs)
            try:
                poly = diff.as_poly(var)
                degree = poly.degree() if poly else None
            except Exception:
                degree = None

            if degree == 1:
                a = poly.coeff_monomial(var)
                b = diff.subs(var, 0)
                steps.append(f"\\text{{Isolate constant terms: }} {sympy.latex(a*var)} = {sympy.latex(-b)}")
                if a != 1:
                    steps.append(
                        f"\\text{{Divide by coefficient }} ({sympy.latex(a)}): {sympy.latex(var)} = \\frac{{{sympy.latex(-b)}}}{{{sympy.latex(a)}}}"
                    )
                final_val = -b / a
                steps.append(f"\\text{{Final solution: }} {sympy.latex(var)} = {sympy.latex(final_val)}")
            elif degree == 2:
                a = poly.coeff_monomial(var**2)
                b = poly.coeff_monomial(var)
                c = poly.coeff_monomial(1)
                steps.append(
                    f"\\text{{Standard form: }} {sympy.latex(diff)} = 0 \\quad (a={sympy.latex(a)}, b={sympy.latex(b)}, c={sympy.latex(c)})"
                )
                disc = b**2 - 4 * a * c
                steps.append(
                    f"\\text{{Discriminant: }} \\Delta = b^2 - 4ac = ({sympy.latex(b)})^2 - 4({sympy.latex(a)})({sympy.latex(c)}) = {sympy.latex(disc)}"
                )
                steps.append(
                    f"\\text{{Apply quadratic formula: }} {sympy.latex(var)} = \\frac{{-({sympy.latex(b)}) \\pm \\sqrt{{{sympy.latex(disc)}}}}}{{2({sympy.latex(a)})}}"
                )
                sols_str = ", ".join(sympy.latex(s) for s in solutions)
                steps.append(f"\\text{{Solutions: }} {sympy.latex(var)} \\in \\{{{sols_str}\\}}")
            elif degree is not None and degree >= 3:
                expanded_lhs = sympy.expand(expr.lhs)
                if expanded_lhs != expr.lhs:
                    steps.append(f"\\text{{Expand left-hand side: }} {sympy.latex(expanded_lhs)} = {sympy.latex(expr.rhs)}")

                expanded_diff = sympy.expand(diff)
                if str(expanded_diff) != str(expanded_lhs) or expr.rhs != 0:
                    steps.append(f"\\text{{Standard form: }} {sympy.latex(expanded_diff)} = 0")

                factored_diff = sympy.factor(expanded_diff)
                if str(factored_diff) != str(expanded_diff):
                    steps.append(f"\\text{{Factor polynomial: }} {sympy.latex(factored_diff)} = 0")

                try:
                    coeff, factors = sympy.factor_list(expanded_diff)
                    if len(factors) > 1 or (len(factors) == 1 and factors[0][1] > 1):
                        for factor, pow_val in factors:
                            f_eq = sympy.Eq(factor, 0)
                            f_sols = sympy.solve(f_eq, var)
                            if not f_sols:
                                continue
                            f_sols_str = ", ".join(sympy.latex(s) for s in f_sols)
                            if pow_val > 1:
                                steps.append(f"\\text{{Factor }} ({sympy.latex(factor)})^{{{pow_val}}} = 0 \\implies {sympy.latex(var)} = {f_sols_str}")
                            else:
                                steps.append(f"\\text{{Factor }} {sympy.latex(factor)} = 0 \\implies {sympy.latex(var)} = {f_sols_str}")
                except Exception:
                    pass

                sols_str = ", ".join(sympy.latex(s) for s in solutions) if solutions else "\\text{No solution}"
                steps.append(f"\\text{{Final solutions: }} {sympy.latex(var)} \\in \\{{{sols_str}\\}}")
            else:
                sols_str = ", ".join(sympy.latex(s) for s in solutions) if solutions else "\\text{No solution}"
                steps.append(f"\\text{{Solutions: }} {sols_str}")
        else:
            sols_str = ", ".join(sympy.latex(s) for s in solutions) if solutions else "\\text{No solution}"
            steps.append(f"\\text{{Solutions: }} {sols_str}")
    else:
        steps.append(f"\\text{{Given expression: }} {sympy.latex(expr)}")
        if simplified is not None and str(simplified) != str(expr):
            steps.append(f"\\text{{Simplified: }} {sympy.latex(simplified)}")
        if numeric_value is not None:
            steps.append(f"\\text{{Evaluated numeric value: }} {numeric_value}")
    return steps


def parse_latex_expression(latex: str) -> sympy.Basic:
    """Parse a LaTeX string into a SymPy expression or Eq object."""
    if not latex or not latex.strip():
        raise SolverError("No LaTeX expression to parse.")

    cleaned = _clean_latex_for_parsing(latex)

    try:
        expr = parse_latex(cleaned)
    except Exception as exc:  # noqa: BLE001
        logger.warning("parse_latex failed for %r: %s", latex, exc)
        raise SolverError(
            "Could not parse the recognized expression as valid mathematics. "
            "The handwriting may have been misread -- try a clearer image."
        ) from exc

    # SymPy's parse_latex parses \pi as Symbol('pi') rather than sympy.pi.
    if hasattr(expr, "atoms") and sympy.Symbol("pi") in expr.atoms(sympy.Symbol):
        expr = expr.subs(sympy.Symbol("pi"), sympy.pi)

    return expr


def _is_ode_expression(expr: sympy.Basic) -> bool:
    """Check if a SymPy expression or Eq represents a differential equation."""
    symbols = {s.name for s in expr.free_symbols} if hasattr(expr, "free_symbols") else set()
    if expr.has(sympy.Derivative):
        # Bare differentiation like \frac{d}{dx}(x^3) is an expression to evaluate,
        # not an ODE, unless it is an equation or involves y / prime notation.
        if isinstance(expr, sympy.Eq) or "y" in symbols:
            return True
        return False
    ode_symbol_names = {"dx", "dy", "dt", "y'", "y''", "y'''", "y^{(1)}", "y^{(2)}", r"\dot{y}", r"\ddot{y}"}
    if symbols & ode_symbol_names:
        return True
    return False


def _try_solve_ode(expr: sympy.Basic, latex: str, cleaned: str) -> Optional[SolveResult]:
    """Attempt to solve an expression or equation as an Ordinary Differential Equation (ODE)."""
    x_sym = sympy.Symbol("x")
    y_sym = sympy.Symbol("y")
    t_sym = sympy.Symbol("t")

    symbols = {s.name for s in expr.free_symbols} if hasattr(expr, "free_symbols") else set()
    deriv_vars = {
        v.name
        for d in expr.atoms(sympy.Derivative)
        for v in d.variables
        if isinstance(v, sympy.Symbol)
    } if expr.has(sympy.Derivative) else set()

    if ("dt" in symbols or "t" in deriv_vars) and "dx" not in symbols and "x" not in deriv_vars:
        indep_sym = t_sym
    else:
        indep_sym = x_sym
    y_func = sympy.Function("y")(indep_sym)

    subs_map = {}
    if "dy" in symbols and ("dx" in symbols or "dt" in symbols):
        if "dx" in symbols:
            subs_map[sympy.Symbol("dx")] = 1
        if "dt" in symbols and indep_sym == t_sym:
            subs_map[sympy.Symbol("dt")] = 1
        subs_map[sympy.Symbol("dy")] = sympy.Derivative(y_func, indep_sym)
        subs_map[y_sym] = y_func
    if "y'" in symbols:
        subs_map[sympy.Symbol("y'")] = sympy.Derivative(y_func, indep_sym)
        subs_map[y_sym] = y_func
    if "y''" in symbols:
        subs_map[sympy.Symbol("y''")] = sympy.Derivative(y_func, indep_sym, 2)
        subs_map[y_sym] = y_func
    if "y'''" in symbols:
        subs_map[sympy.Symbol("y'''")] = sympy.Derivative(y_func, indep_sym, 3)
        subs_map[y_sym] = y_func

    if y_sym in symbols and y_sym not in subs_map:
        subs_map[y_sym] = y_func

    ode_expr = expr.subs(subs_map) if subs_map else expr.subs({y_sym: y_func})

    if not isinstance(ode_expr, sympy.Eq):
        ode_expr = sympy.Eq(ode_expr, 0)

    try:
        sol = sympy.dsolve(ode_expr, y_func)
    except Exception as exc:  # noqa: BLE001
        logger.info("sympy.dsolve failed for %r: %s", latex, exc)
        return None

    solutions_list = [sol] if not isinstance(sol, list) else sol
    readable_solutions = [str(s) for s in solutions_list]

    steps: List[str] = [f"\\text{{Given differential equation: }} {sympy.latex(expr)}"]
    
    try:
        hints = [h for h in sympy.classify_ode(ode_expr, y_func) if not h.endswith("_Integral")]
        if hints:
            primary_hint = hints[0]
            readable_type = primary_hint.replace("_", " ").title()
            steps.append(f"\\text{{Classification: }} \\text{{{readable_type}}}")
    except Exception:
        pass

    steps.append(f"\\text{{Standard ODE form: }} {sympy.latex(ode_expr)}")
    for s in solutions_list:
        steps.append(f"\\text{{General solution: }} {sympy.latex(s)}")

    return SolveResult(
        original_latex=latex,
        sympy_input=cleaned,
        kind="equation",
        solutions=readable_solutions,
        simplified=str(sympy.simplify(ode_expr.lhs - ode_expr.rhs)),
        steps=steps,
    )


def _extract_system_equations(latex: str) -> List[str]:
    """Extract individual equation LaTeX strings if the input contains a system of equations."""
    raw = latex.strip().strip("$")
    cleaned = re.sub(
        r"\\begin\{(?:array|cases|aligned|matrix|pmatrix|bmatrix|gather|subarray)\}(?:\{[^}]*\})?",
        "",
        raw,
    )
    cleaned = re.sub(
        r"\\end\{(?:array|cases|aligned|matrix|pmatrix|bmatrix|gather|subarray)\}",
        "",
        cleaned,
    )
    cleaned = cleaned.replace("&", "")
    cleaned = re.sub(r"^\s*\\left\s*(?:\\\{|\.)\s*", "", cleaned)
    cleaned = re.sub(r"\s*\\right\s*(?:\\\}|\.)\s*$", "", cleaned)

    parts = re.split(r"\\\\|\\cr|\n|;", cleaned)
    if len(parts) == 1 and cleaned.count("=") > 1:
        if r"\quad" in cleaned:
            parts = cleaned.split(r"\quad")
        elif r"\qquad" in cleaned:
            parts = cleaned.split(r"\qquad")
        elif "," in cleaned:
            parts = cleaned.split(",")

    eq_strings = []
    for part in parts:
        p = part.strip()
        while p.startswith("{") and p.endswith("}"):
            depth = 0
            is_wrapped = True
            for i, char in enumerate(p):
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                if depth == 0 and i < len(p) - 1:
                    is_wrapped = False
                    break
            if is_wrapped:
                p = p[1:-1].strip()
            else:
                break
        if p and "=" in p:
            eq_strings.append(p)

    return eq_strings if len(eq_strings) > 1 else []


def _try_solve_system(latex: str) -> Optional[SolveResult]:
    """Attempt to parse and solve a system of multiple equations."""
    eq_strings = _extract_system_equations(latex)
    if not eq_strings:
        return None

    parsed_eqs = []
    for eq_str in eq_strings:
        try:
            parsed = parse_latex_expression(eq_str)
            parsed_eqs.append(parsed)
        except Exception as exc:  # noqa: BLE001
            logger.info("Failed to parse system component %r: %s", eq_str, exc)
            return None

    if len(parsed_eqs) < 2:
        return None

    all_symbols = sorted(
        list(set().union(*[e.free_symbols for e in parsed_eqs if hasattr(e, "free_symbols")])),
        key=lambda s: s.name,
    )
    if not all_symbols:
        return None

    try:
        solutions = sympy.solve(parsed_eqs, all_symbols)
    except Exception as exc:  # noqa: BLE001
        logger.warning("sympy.solve failed for system %r: %s", latex, exc)
        return None

    readable_solutions = []
    if isinstance(solutions, dict):
        readable_solutions.append(
            ", ".join(f"{k.name} = {sympy.latex(v)}" for k, v in sorted(solutions.items(), key=lambda item: item[0].name))
        )
    elif isinstance(solutions, list):
        for sol in solutions:
            if isinstance(sol, dict):
                readable_solutions.append(
                    ", ".join(f"{k.name} = {sympy.latex(v)}" for k, v in sorted(sol.items(), key=lambda item: item[0].name))
                )
            elif isinstance(sol, tuple):
                readable_solutions.append(
                    ", ".join(f"{sym.name} = {sympy.latex(val)}" for sym, val in zip(all_symbols, sol))
                )
            else:
                readable_solutions.append(str(sol))

    steps = ["\\text{System of equations:}"]
    for idx, eq in enumerate(parsed_eqs, start=1):
        steps.append(f"\\text{{Eq ({idx}): }} {sympy.latex(eq)}")

    if readable_solutions:
        for s in readable_solutions:
            steps.append(f"\\text{{Final Solution: }} {s}")
    else:
        steps.append("\\text{No solution found}")

    return SolveResult(
        original_latex=latex,
        sympy_input="; ".join(eq_strings),
        kind="system",
        solutions=readable_solutions,
        steps=steps,
    )


def solve_expression(latex: str) -> SolveResult:
    """Parse and solve/simplify a recognized LaTeX equation or expression."""
    system_result = _try_solve_system(latex)
    if system_result is not None:
        return system_result

    expr = parse_latex_expression(latex)
    cleaned = _clean_latex_for_parsing(latex)

    # Check if this expression is a differential equation
    if _is_ode_expression(expr):
        ode_result = _try_solve_ode(expr, latex, cleaned)
        if ode_result is not None:
            return ode_result

    # `parse_latex` auto-evaluates constant equalities (e.g. "2+2=4" -> S.true,
    # "1=2" -> S.false) into BooleanAtom rather than Eq.
    if isinstance(expr, sympy.logic.boolalg.BooleanAtom):
        is_true = bool(expr)
        verdict = "True (identity)" if is_true else "False (contradiction)"
        steps = [
            f"\\text{{Given equation: }} {cleaned}",
            f"\\text{{Result: }} \\text{{{verdict}}}",
        ]
        return SolveResult(
            original_latex=latex,
            sympy_input=cleaned,
            kind="equation",
            solutions=[verdict] if is_true else [],
            simplified=str(expr),
            steps=steps,
        )

    # `parse_latex` turns "a = b" into an Eq(a, b) automatically when the
    # source contains a top-level "=".
    if isinstance(expr, sympy.Eq):
        free_symbols = sorted(expr.free_symbols, key=lambda s: s.name)
        try:
            solutions = sympy.solve(expr, *free_symbols) if free_symbols else []
        except NotImplementedError as exc:
            raise SolverError(
                "SymPy could not solve this equation symbolically."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            logger.warning("sympy.solve failed for %r: %s", latex, exc)
            raise SolverError("This equation could not be solved.") from exc

        readable_solutions = [str(sol) for sol in solutions] if solutions else []
        steps = _generate_solution_steps(expr, solutions)
        return SolveResult(
            original_latex=latex,
            sympy_input=cleaned,
            kind="equation",
            solutions=readable_solutions,
            simplified=str(sympy.simplify(expr.lhs - expr.rhs)),
            steps=steps,
        )

    # Bare expression: evaluate calculus/aggregate forms, simplify symbolically,
    # and if it has no free variables, also compute a numeric value.
    try:
        evaluated = expr.doit() if hasattr(expr, "doit") else expr
        simplified = sympy.simplify(evaluated)
    except Exception as exc:  # noqa: BLE001
        logger.warning("sympy.simplify failed for %r: %s", latex, exc)
        raise SolverError("This expression could not be simplified.") from exc

    numeric_value = None
    if not simplified.free_symbols:
        try:
            numeric_value = str(sympy.nsimplify(simplified).evalf(10))
        except Exception:  # noqa: BLE001
            numeric_value = None

    steps = _generate_solution_steps(expr, [], simplified=simplified, numeric_value=numeric_value)

    return SolveResult(
        original_latex=latex,
        sympy_input=cleaned,
        kind="expression",
        simplified=str(simplified),
        numeric_value=numeric_value,
        steps=steps,
    )

