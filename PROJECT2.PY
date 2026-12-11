
import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# PROJECT 2: NONLINEAR CURVE FITTING USING LEAST SQUARES
# Newton, Levenberg-Marquardt and Hybrid Newton-LM
# ============================================================

# -------------------- EXPERIMENTAL DATA --------------------

x = np.array([0.0, 0.5, 1.0, 1.5, 2.0,
              2.5, 3.0, 3.5, 4.0, 4.5])

y = np.array([2.20, 2.75, 3.55, 4.65, 6.05,
              7.90, 10.20, 13.10, 16.80, 21.30])

initial_guess = np.array([1.0, 0.3, 1.0])

TOL = 1e-6
MAX_ITER = 200
LAMBDA_INITIAL = 0.01
LAMBDA_INCREASE = 10.0
LAMBDA_DECREASE = 0.3
MIN_LAMBDA = 1e-15
MAX_NEWTON_TRIALS = 40
MAX_LM_TRIALS = 30
CONDITION_LIMIT = 1e12

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------- MATHEMATICAL FUNCTIONS --------------------

def model(x_values, theta):
    a, b, c = theta
    return a * np.exp(b * x_values) + c


def residual(theta):
    return model(x, theta) - y


def objective(theta):
    r = residual(theta)
    return 0.5 * np.sum(r ** 2)


def calculate_sse(theta):
    return np.sum(residual(theta) ** 2)


def jacobian(theta):
    a, b, c = theta
    e = np.exp(b * x)

    return np.column_stack((
        e,
        a * x * e,
        np.ones(len(x))
    ))


def gradient(theta):
    J = jacobian(theta)
    r = residual(theta)
    return J.T @ r


def exact_hessian(theta):
    a, b, c = theta

    J = jacobian(theta)
    r = residual(theta)

    H = J.T @ J

    e = np.exp(b * x)

    second_term = np.zeros((3, 3))

    second_term[0, 1] = np.sum(r * x * e)
    second_term[1, 0] = second_term[0, 1]

    second_term[1, 1] = np.sum(r * a * x ** 2 * e)

    H = H + second_term

    return 0.5 * (H + H.T)


def hessian_min_eigenvalue(theta):
    H = exact_hessian(theta)
    return np.min(np.linalg.eigvalsh(H))


def condition_number(A):
    try:
        return np.linalg.cond(A)
    except np.linalg.LinAlgError:
        return np.inf


# -------------------- COMMON LOGGING --------------------

def make_record(k, theta, method, alpha=None,
                damping=None, rejected=0, reason=""):

    g = gradient(theta)
    H = exact_hessian(theta)

    return {
        "iteration": k,
        "a": theta[0],
        "b": theta[1],
        "c": theta[2],
        "objective": objective(theta),
        "SSE": calculate_sse(theta),
        "gradient_norm": np.linalg.norm(g),
        "step_norm": 0.0,
        "method": method,
        "alpha": alpha,
        "damping": damping,
        "rejected": rejected,
        "min_hessian_eigenvalue":
            np.min(np.linalg.eigvalsh(H)),
        "condition_number": condition_number(H),
        "reason": reason
    }


# -------------------- NEWTON METHOD --------------------

def newton_method(start):

    theta = np.array(start, dtype=float)

    history = []
    failed_checks = 0
    rejected_total = 0
    status = "Failed"

    history.append(
        make_record(0, theta, "Initial")
    )

    start_time = time.perf_counter()

    for k in range(1, MAX_ITER + 1):

        g = gradient(theta)
        H = exact_hessian(theta)

        if np.linalg.norm(g) <= TOL:
            status = "Converged"
            break

        if condition_number(H) > CONDITION_LIMIT:
            failed_checks += 1
            status = "Failed: Ill-conditioned Hessian"
            break

        try:
            p = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            failed_checks += 1
            status = "Failed: Singular Hessian"
            break

        if not np.all(np.isfinite(p)):
            failed_checks += 1
            status = "Failed: Invalid direction"
            break

        if np.dot(g, p) >= 0:
            failed_checks += 1
            status = "Failed: Non-descent direction"
            break

        old_F = objective(theta)
        accepted = False
        alpha = 1.0
        rejected = 0

        for trial in range(MAX_NEWTON_TRIALS):

            candidate = theta + alpha * p
            trial_F = objective(candidate)

            if np.isfinite(trial_F) and trial_F < old_F:
                accepted = True
                break

            rejected += 1
            alpha *= 0.5

        rejected_total += rejected

        if not accepted:
            status = "Failed: No improving Newton step"
            break

        old_theta = theta.copy()
        theta = candidate

        record = make_record(
            k, theta, "Newton",
            alpha=alpha,
            rejected=rejected
        )

        record["step_norm"] = np.linalg.norm(theta - old_theta)

        history.append(record)

        if np.linalg.norm(gradient(theta)) <= TOL:
            status = "Converged"
            break

    runtime = time.perf_counter() - start_time

    return {
        "name": "Newton",
        "theta": theta,
        "history": history,
        "status": status,
        "runtime": runtime,
        "failed_checks": failed_checks,
        "rejected": rejected_total
    }


# -------------------- LEVENBERG-MARQUARDT METHOD --------------------

def lm_method(start, initial_lambda=LAMBDA_INITIAL):

    theta = np.array(start, dtype=float)
    damping = initial_lambda

    history = []
    trial_history = []

    rejected_total = 0
    status = "Failed"

    history.append(
        make_record(0, theta, "Initial")
    )

    start_time = time.perf_counter()

    for k in range(1, MAX_ITER + 1):

        g = gradient(theta)
        J = jacobian(theta)

        if np.linalg.norm(g) <= TOL:
            status = "Converged"
            break

        A = J.T @ J
        old_F = objective(theta)

        accepted = False
        rejected = 0

        applied_lambda = None
        accepted_candidate = None
        accepted_step = None

        for trial in range(MAX_LM_TRIALS):

            current_lambda = damping
            system = A + current_lambda * np.eye(3)

            try:
                if condition_number(system) > CONDITION_LIMIT:
                    raise np.linalg.LinAlgError

                p = np.linalg.solve(system, -g)

            except np.linalg.LinAlgError:
                rejected += 1
                rejected_total += 1

                trial_history.append({
                    "iteration": k,
                    "lambda": current_lambda,
                    "trial_objective": np.nan,
                    "accepted": False
                })

                damping *= LAMBDA_INCREASE
                continue

            candidate = theta + p
            trial_F = objective(candidate)

            is_accepted = (
                np.isfinite(trial_F) and trial_F < old_F
            )

            trial_history.append({
                "iteration": k,
                "lambda": current_lambda,
                "trial_objective": trial_F,
                "accepted": is_accepted
            })

            if is_accepted:
                accepted = True
                accepted_candidate = candidate
                accepted_step = p
                applied_lambda = current_lambda
                break

            rejected += 1
            rejected_total += 1
            damping *= LAMBDA_INCREASE

        if not accepted:
            status = "Failed: LM trial limit reached"
            break

        old_theta = theta.copy()
        theta = accepted_candidate

        record = make_record(
            k,
            theta,
            "LM",
            damping=applied_lambda,
            rejected=rejected
        )

        record["step_norm"] = np.linalg.norm(accepted_step)

        history.append(record)

        damping = max(
            MIN_LAMBDA,
            applied_lambda * LAMBDA_DECREASE
        )

        if np.linalg.norm(gradient(theta)) <= TOL:
            status = "Converged"
            break

    runtime = time.perf_counter() - start_time

    return {
        "name": "LM",
        "theta": theta,
        "history": history,
        "trial_history": trial_history,
        "status": status,
        "runtime": runtime,
        "failed_checks": 0,
        "rejected": rejected_total
    }


# -------------------- HYBRID NEWTON-LM METHOD --------------------

def hybrid_method(start):

    theta = np.array(start, dtype=float)
    damping = LAMBDA_INITIAL

    history = []
    trial_history = []

    failed_checks = 0
    rejected_total = 0
    status = "Failed"

    history.append(
        make_record(0, theta, "Initial")
    )

    start_time = time.perf_counter()

    for k in range(1, MAX_ITER + 1):

        g = gradient(theta)
        H = exact_hessian(theta)

        if np.linalg.norm(g) <= TOL:
            status = "Converged"
            break

        accepted = False
        accepted_method = None
        accepted_candidate = None
        accepted_step = None

        applied_alpha = None
        applied_lambda = None
        rejected = 0
        reason = ""

        # First attempt exact Newton

        try:
            min_eigenvalue = np.min(np.linalg.eigvalsh(H))

            if min_eigenvalue <= 0:
                raise np.linalg.LinAlgError(
                    "Hessian is not positive definite"
                )

            if condition_number(H) > CONDITION_LIMIT:
                raise np.linalg.LinAlgError(
                    "Hessian is ill-conditioned"
                )

            np.linalg.cholesky(H)

            p = np.linalg.solve(H, -g)

            if np.dot(g, p) >= 0:
                raise np.linalg.LinAlgError(
                    "Newton direction is not descent"
                )

            old_F = objective(theta)
            alpha = 1.0

            for trial in range(MAX_NEWTON_TRIALS):

                candidate = theta + alpha * p
                trial_F = objective(candidate)

                if np.isfinite(trial_F) and trial_F < old_F:
                    accepted = True
                    accepted_method = "Newton"
                    accepted_candidate = candidate
                    accepted_step = alpha * p
                    applied_alpha = alpha
                    break

                rejected += 1
                rejected_total += 1
                alpha *= 0.5

            if not accepted:
                reason = "Newton line search failed"

        except np.linalg.LinAlgError as error:
            failed_checks += 1
            reason = str(error)

        # If Newton is unsafe, use LM

        if not accepted:

            J = jacobian(theta)
            A = J.T @ J
            old_F = objective(theta)

            lm_accepted = False

            for trial in range(MAX_LM_TRIALS):

                current_lambda = damping
                system = A + current_lambda * np.eye(3)

                try:
                    if condition_number(system) > CONDITION_LIMIT:
                        raise np.linalg.LinAlgError

                    p_lm = np.linalg.solve(system, -g)

                except np.linalg.LinAlgError:

                    rejected += 1
                    rejected_total += 1

                    trial_history.append({
                        "iteration": k,
                        "lambda": current_lambda,
                        "trial_objective": np.nan,
                        "accepted": False
                    })

                    damping *= LAMBDA_INCREASE
                    continue

                candidate = theta + p_lm
                trial_F = objective(candidate)

                is_accepted = (
                    np.isfinite(trial_F) and trial_F < old_F
                )

                trial_history.append({
                    "iteration": k,
                    "lambda": current_lambda,
                    "trial_objective": trial_F,
                    "accepted": is_accepted
                })

                if is_accepted:

                    lm_accepted = True
                    accepted = True
                    accepted_method = "LM"
                    accepted_candidate = candidate
                    accepted_step = p_lm
                    applied_lambda = current_lambda
                    break

                rejected += 1
                rejected_total += 1
                damping *= LAMBDA_INCREASE

            if not lm_accepted:
                status = "Failed: Both Newton and LM failed"
                break

        old_theta = theta.copy()
        theta = accepted_candidate

        record = make_record(
            k,
            theta,
            accepted_method,
            alpha=applied_alpha,
            damping=applied_lambda,
            rejected=rejected,
            reason=reason
        )

        record["step_norm"] = np.linalg.norm(accepted_step)

        history.append(record)

        if accepted_method == "LM":
            damping = max(
                MIN_LAMBDA,
                applied_lambda * LAMBDA_DECREASE
            )

        if np.linalg.norm(gradient(theta)) <= TOL:
            status = "Converged"
            break

    runtime = time.perf_counter() - start_time

    return {
        "name": "Hybrid",
        "theta": theta,
        "history": history,
        "trial_history": trial_history,
        "status": status,
        "runtime": runtime,
        "failed_checks": failed_checks,
        "rejected": rejected_total
    }


# -------------------- CSV FILE SAVING --------------------

def save_history(result, filename):

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result["history"][0].keys()
        )

        writer.writeheader()
        writer.writerows(result["history"])


def save_trials(trials, filename):

    if not trials:
        return

    path = os.path.join(OUTPUT_DIR, filename)

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=trials[0].keys()
        )

        writer.writeheader()
        writer.writerows(trials)


# -------------------- PRINT RESULTS --------------------

def print_result(result):

    a, b, c = result["theta"]
    last = result["history"][-1]

    print("\n", "=" * 60)
    print(result["name"], "METHOD")
    print("=" * 60)

    print("a =", a)
    print("b =", b)
    print("c =", c)

    print("Final objective =", objective(result["theta"]))
    print("Final SSE =", calculate_sse(result["theta"]))
    print("Gradient norm =", np.linalg.norm(gradient(result["theta"])))

    print("Accepted iterations =", len(result["history"]) - 1)
    print("Rejected trials =", result["rejected"])
    print("Failed Newton checks =", result["failed_checks"])

    print("Status =", result["status"])
    print("Runtime =", result["runtime"], "seconds")

    print("Final minimum Hessian eigenvalue =",
          hessian_min_eigenvalue(result["theta"]))


def save_comparison(results):

    path = os.path.join(OUTPUT_DIR, "comparison.csv")

    with open(path, "w", newline="") as file:

        fields = [
            "Method", "a", "b", "c", "Objective", "SSE",
            "Gradient norm", "Accepted iterations",
            "Rejected trials", "Failed checks",
            "Status", "Runtime", "Minimum Hessian eigenvalue"
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in results:

            theta = result["theta"]

            writer.writerow({
                "Method": result["name"],
                "a": theta[0],
                "b": theta[1],
                "c": theta[2],
                "Objective": objective(theta),
                "SSE": calculate_sse(theta),
                "Gradient norm": np.linalg.norm(gradient(theta)),
                "Accepted iterations": len(result["history"]) - 1,
                "Rejected trials": result["rejected"],
                "Failed checks": result["failed_checks"],
                "Status": result["status"],
                "Runtime": result["runtime"],
                "Minimum Hessian eigenvalue":
                    hessian_min_eigenvalue(theta)
            })


# -------------------- FIGURE 1: FITTED CURVES --------------------

def figure1(results):

    plt.figure(figsize=(10, 6))

    plt.scatter(x, y, color="black", label="Experimental data", zorder=5)

    xx = np.linspace(0, 4.5, 300)

    plt.plot(xx, model(xx, initial_guess),
             "--", label="Initial model")

    for result in results:

        plt.plot(
            xx,
            model(xx, result["theta"]),
            label=result["name"]
        )

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Figure 1: Data and Fitted Curves")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure1_Fitted_Curves.png"),
                dpi=300)
    plt.close()


# -------------------- FIGURE 2: OBJECTIVE HISTORY --------------------

def figure2(results):

    plt.figure(figsize=(9, 6))

    for result in results:

        iterations = [r["iteration"] for r in result["history"]]
        values = [r["objective"] for r in result["history"]]

        plt.semilogy(iterations, values, marker="o",
                     label=result["name"])

    plt.xlabel("Accepted Iteration")
    plt.ylabel("Objective F")
    plt.title("Figure 2: Objective History")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure2_Objective_History.png"),
                dpi=300)
    plt.close()


# -------------------- FIGURE 3: GRADIENT NORM --------------------

def figure3(results):

    plt.figure(figsize=(9, 6))

    for result in results:

        iterations = [r["iteration"] for r in result["history"]]
        values = [r["gradient_norm"] for r in result["history"]]

        plt.semilogy(iterations, values, marker="o",
                     label=result["name"])

    plt.axhline(TOL, linestyle="--",
                label="Stopping tolerance")

    plt.xlabel("Accepted Iteration")
    plt.ylabel("Gradient Norm")
    plt.title("Figure 3: Gradient Norm History")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure3_Gradient_Norm.png"),
                dpi=300)
    plt.close()


# -------------------- FIGURE 4: LM DAMPING --------------------

def figure4(lm_result, hybrid_result):

    plt.figure(figsize=(10, 5))

    for result in [lm_result, hybrid_result]:

        records = [
            r for r in result["history"]
            if r["damping"] is not None
        ]

        iterations = [r["iteration"] for r in records]
        damping = [r["damping"] for r in records]

        plt.semilogy(iterations, damping, marker="o",
                     label=result["name"])

    plt.xlabel("Accepted Iteration")
    plt.ylabel("Applied Damping λ")
    plt.title("Figure 4: LM Damping History")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure4_Damping_History.png"),
                dpi=300)
    plt.close()


# -------------------- FIGURE 5: RESIDUAL ANALYSIS --------------------

def figure5(results):

    fig, axes = plt.subplots(2, 1, figsize=(9, 8))

    for result in results:

        prediction = model(x, result["theta"])
        errors = y - prediction

        axes[0].plot(x, errors, marker="o",
                     label=result["name"])

        if result["name"] in ["LM", "Hybrid"]:
            axes[1].plot(x, errors, marker="o",
                         label=result["name"])

    axes[0].axhline(0, linestyle="--")
    axes[1].axhline(0, linestyle="--")

    axes[0].set_title("Residuals for All Methods")
    axes[1].set_title("Magnified Residuals: LM and Hybrid")

    axes[0].set_ylabel("Observed - Predicted")
    axes[1].set_ylabel("Observed - Predicted")

    axes[0].set_xlabel("x")
    axes[1].set_xlabel("x")

    axes[0].legend()
    axes[1].legend()

    axes[0].grid(True)
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure5_Residual_Analysis.png"),
                dpi=300)
    plt.close()


# -------------------- FIGURE 6: HYBRID STEP SELECTION --------------------

def figure6(hybrid_result):

    records = hybrid_result["history"][1:]

    iterations = [r["iteration"] for r in records]

    eigenvalues = [
        r["min_hessian_eigenvalue"] for r in records
    ]

    methods = [r["method"] for r in records]

    fig, axes = plt.subplots(2, 1, figsize=(9, 8))

    axes[0].plot(iterations, eigenvalues, marker="o")
    axes[0].axhline(0, linestyle="--")
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_title("Minimum Hessian Eigenvalue")
    axes[0].set_ylabel("Minimum Eigenvalue")
    axes[0].grid(True)

    method_values = [
        1 if method == "Newton" else 0
        for method in methods
    ]

    axes[1].step(iterations, method_values, where="mid")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["LM", "Newton"])
    axes[1].set_xlabel("Accepted Iteration")
    axes[1].set_title("Hybrid Method Selection")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure6_Hybrid_Selection.png"),
                dpi=300)
    plt.close()

    counts = {
        "Newton": methods.count("Newton"),
        "LM": methods.count("LM")
    }

    plt.figure(figsize=(6, 6))
    plt.pie(
        counts.values(),
        labels=counts.keys(),
        autopct="%1.2f%%",
        startangle=90
    )
    plt.title("Hybrid Method: Newton and LM Share")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure6_Method_Share.png"),
                dpi=300)
    plt.close()


# -------------------- EXPERIMENT 1: INITIAL GUESS SENSITIVITY --------------------

def experiment_initial_guesses():

    guesses = {
        "Given": np.array([1.0, 0.3, 1.0]),
        "Near": np.array([2.0, 0.5, 0.0]),
        "Challenging": np.array([0.2, 0.05, 5.0])
    }

    rows = []

    for guess_name, guess in guesses.items():

        methods = [
            newton_method(guess),
            lm_method(guess),
            hybrid_method(guess)
        ]

        for result in methods:

            theta = result["theta"]

            rows.append({
                "Guess": guess_name,
                "Method": result["name"],
                "a": theta[0],
                "b": theta[1],
                "c": theta[2],
                "Objective": objective(theta),
                "Iterations": len(result["history"]) - 1,
                "Status": result["status"]
            })

    with open(os.path.join(OUTPUT_DIR, "initial_guess_experiment.csv"),
              "w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    return rows


# -------------------- FIGURE 7: INITIAL GUESS EXPERIMENT --------------------

def figure7(rows):

    guesses = ["Given", "Near", "Challenging"]
    methods = ["Newton", "LM", "Hybrid"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for method in methods:

        values = []
        iterations = []

        for guess in guesses:

            record = next(
                r for r in rows
                if r["Guess"] == guess and r["Method"] == method
            )

            values.append(record["Objective"])
            iterations.append(record["Iterations"])

        axes[0].plot(guesses, values, marker="o", label=method)
        axes[1].plot(guesses, iterations, marker="o", label=method)

    axes[0].set_yscale("log")
    axes[0].set_title("Final Objective")
    axes[0].set_ylabel("Objective F")

    axes[1].set_title("Accepted Iterations")
    axes[1].set_ylabel("Iterations")

    for ax in axes:
        ax.set_xlabel("Initial Guess")
        ax.legend()
        ax.grid(True)

    plt.suptitle("Figure 7: Initial Guess Sensitivity")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure7_Initial_Guess.png"),
                dpi=300)
    plt.close()


# -------------------- EXPERIMENT 3: INITIAL DAMPING --------------------

def experiment_damping():

    initial_values = [1e-4, 1e-2, 1.0]

    results = []

    for value in initial_values:

        result = lm_method(initial_guess, value)

        results.append({
            "initial_lambda": value,
            "accepted": len(result["history"]) - 1,
            "rejected": result["rejected"],
            "total_trials":
                len(result["history"]) - 1 + result["rejected"],
            "final_objective": objective(result["theta"]),
            "status": result["status"],
            "history": result["history"]
        })

    with open(os.path.join(OUTPUT_DIR, "damping_experiment.csv"),
              "w", newline="") as file:

        fields = [
            "initial_lambda", "accepted", "rejected",
            "total_trials", "final_objective", "status"
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for r in results:
            writer.writerow({
                k: r[k] for k in fields
            })

    return results


# -------------------- FIGURE 9: DAMPING COMPARISON --------------------

def figure9(results):

    plt.figure(figsize=(9, 6))

    for result in results:

        iterations = [
            r["iteration"] for r in result["history"]
        ]

        values = [
            r["objective"] for r in result["history"]
        ]

        plt.semilogy(
            iterations,
            values,
            marker="o",
            label=f"Initial λ = {result['initial_lambda']}"
        )

    plt.xlabel("Accepted Iteration")
    plt.ylabel("Objective F")
    plt.title("Figure 9: Initial LM Damping Comparison")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure9_Damping_Comparison.png"),
                dpi=300)
    plt.close()


# -------------------- EXPERIMENT 4: QUADRATIC COMPARISON --------------------

def quadratic_comparison():

    Q = np.column_stack((
        x ** 2,
        x,
        np.ones(len(x))
    ))

    coefficients, residuals, rank, singular_values = np.linalg.lstsq(
        Q, y, rcond=None
    )

    prediction = Q @ coefficients

    quadratic_sse = np.sum((prediction - y) ** 2)

    hybrid = hybrid_method(initial_guess)
    exponential_sse = calculate_sse(hybrid["theta"])

    improvement = (
        (quadratic_sse - exponential_sse) / quadratic_sse
    ) * 100

    print("\nQUADRATIC MODEL")
    print("A =", coefficients[0])
    print("B =", coefficients[1])
    print("C =", coefficients[2])
    print("Quadratic SSE =", quadratic_sse)
    print("Exponential SSE =", exponential_sse)
    print("SSE reduction =", improvement, "%")

    return coefficients, quadratic_sse, hybrid["theta"], exponential_sse


# -------------------- FIGURE 10: EXPONENTIAL VS QUADRATIC --------------------

def figure10(comparison):

    coefficients, quadratic_sse, theta, exponential_sse = comparison

    xx = np.linspace(0, 4.5, 300)

    quadratic_curve = (
        coefficients[0] * xx ** 2
        + coefficients[1] * xx
        + coefficients[2]
    )

    exponential_curve = model(xx, theta)

    plt.figure(figsize=(9, 6))

    plt.scatter(x, y, color="black", label="Experimental data")

    plt.plot(xx, quadratic_curve,
             label="Quadratic model")

    plt.plot(xx, exponential_curve,
             label="Exponential model")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Figure 10: Exponential vs Quadratic Model")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Figure10_Model_Comparison.png"),
                dpi=300)
    plt.close()

    with open(os.path.join(OUTPUT_DIR, "model_comparison.csv"),
              "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Model", "Parameters", "SSE", "Objective"])

        writer.writerow([
            "Quadratic", 3, quadratic_sse, quadratic_sse / 2
        ])

        writer.writerow([
            "Exponential", 3, exponential_sse, exponential_sse / 2
        ])


# -------------------- MAIN PROGRAM --------------------

def main():

    print("\nPROJECT 2: NONLINEAR CURVE FITTING")
    print("Model: f(x) = a * exp(b*x) + c")

    # Run all three main methods

    newton = newton_method(initial_guess)
    lm = lm_method(initial_guess)
    hybrid = hybrid_method(initial_guess)

    results = [newton, lm, hybrid]

    # Print results and save histories

    for result in results:

        print_result(result)

        save_history(
            result,
            result["name"].lower() + "_history.csv"
        )

    save_comparison(results)

    save_trials(
        lm["trial_history"],
        "lm_trial_history.csv"
    )

    save_trials(
        hybrid["trial_history"],
        "hybrid_trial_history.csv"
    )

    # Generate main figures

    figure1(results)
    figure2(results)
    figure3(results)
    figure4(lm, hybrid)
    figure5(results)
    figure6(hybrid)

    # Initial guess experiment and Figure 7

    guess_results = experiment_initial_guesses()
    figure7(guess_results)

    # Initial damping experiment and Figure 9

    damping_results = experiment_damping()
    figure9(damping_results)

    # Quadratic comparison and Figure 10

    comparison = quadratic_comparison()
    figure10(comparison)

    print("\n" + "=" * 60)
    print("ALL CALCULATIONS COMPLETED")
    print("=" * 60)

    print("Figures and CSV files saved inside:", OUTPUT_DIR)

    print("\nGenerated figures:")
    for name in [
        "Figure1_Fitted_Curves.png",
        "Figure2_Objective_History.png",
        "Figure3_Gradient_Norm.png",
        "Figure4_Damping_History.png",
        "Figure5_Residual_Analysis.png",
        "Figure6_Hybrid_Selection.png",
        "Figure6_Method_Share.png",
        "Figure7_Initial_Guess.png",
        "Figure9_Damping_Comparison.png",
        "Figure10_Model_Comparison.png"
    ]:
        print(name)


if __name__ == "__main__":
    main()
