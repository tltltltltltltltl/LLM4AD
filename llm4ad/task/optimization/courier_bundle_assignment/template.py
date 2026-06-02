template_program = '''
def solve(input_text: str) -> list:
    """
    Select task-bundle to courier assignments for the courier bundle assignment problem.

    Input:
        input_text: TSV text with a header and rows:
            task_id_list<TAB>courier_id<TAB>total_score<TAB>willingness
        Example task_id_list values are "T0012" or "T0012,T0034".

    Output:
        A list of (task_id_list_str, [courier_id, ...]) pairs.
        Example:
            [("T0012,T0034", ["C001", "C007"]), ("T0005", ["C003"])]

    Feasibility rules:
        - Each courier can be used at most once.
        - Multiple couriers may be assigned to the exact same task_id_list as backup couriers.
        - No task may appear in more than one selected task_id_list in the output.
          For example, selecting both "T001,T002" and "T002,T003" is invalid because
          task "T002" would be assigned twice.
        - Every returned (task_id_list, courier_id) pair must exist in the input.
        - Use only the Python standard library.
        - Put all imports, helper functions, and helper data structures inside solve().
          Do not rely on any class, import, variable, or helper defined outside solve().

    Objective:
        Minimize:
            sum(group_expected_score(bundle)) + 100 * sum(miss(task))
        where for the couriers S assigned to one selected task_id_list:
            group_miss(S) = product(1 - willingness_c for c in S)
            group_expected_score(S) =
                (1 - group_miss(S)) * sum(willingness_c * total_score_c for c in S)
                / sum(willingness_c for c in S)
        miss(task) is the miss probability of the selected task_id_list that covers
        the task. If a task is not covered by any selected task_id_list, miss(task)=1.
    """
    return []
'''

task_description = """
Given task bundles and courier offers, choose assignments that minimize expected total cost.
Each input row gives a task bundle, a courier, a total_score cost, and a willingness probability.
For one selected task bundle with backup couriers S, miss(S)=product(1-w_c), and
group_expected_score(S)=(1-miss(S))*sum(w_c*score_c)/sum(w_c).
The final objective is sum of group_expected_score over selected bundles plus 100 times the
miss probability of every task. The solver should return valid assignments in the contest
interface format: [(task_id_list_str, [courier_id, ...]), ...].

Important feasibility constraint: two different selected task_id_list strings must be
task-disjoint. A task can be covered by only one selected bundle. It is valid to assign
multiple backup couriers to the same selected task_id_list, but it is invalid to select
two different bundles that share any task.

Implementation constraint: LLM4AD evaluates only the body of solve(). Any generated
imports, helper classes, helper functions, or global variables outside solve() are not
available during evaluation. If an algorithm needs them, define them inside solve().
"""
