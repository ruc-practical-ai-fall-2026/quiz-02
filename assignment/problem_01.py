"""problem_01.py - local explainability for tabular data (20/40 points)

Write the lines of code to fill in the blanks and make the unit tests pass.
Pay attention to the instructions in the function docstring carefully. Partial
credit will be awarded for non-passing unit tests.

Problems and parts of problems do not depend on each other. Be sure to move on
to the next problem if you get stuck on one problem.

**TIP**: To uncomment multiple lines in VS Code, highlight them and use
`Ctrl` + `/`.

Functions:
    problem_01: Function to execute problem_01, returns the key of the least
        important feature (should be 1 if correct).
"""

import lime
import lime.lime_tabular
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from assignment.example_data.data_generation import generate_challenge_dataset


def problem_01():
    """Problem 01 (20 points).

    This problem involves using LIME to explain a classifier's decisions.
    Inside the blank space, write the code to pass the instance of the LIME
    explainer (created for you outside the blank space) a valid classifier to
    be used to generate the explanation and a sample to explain. Be sure that
    the classifier function passed to the explainer conforms to the signature
    that LIME expects.

    Pass the explainer the sample at index `explain_index`, the reference to
    the classifier function, and the number of features. Return the explanation
    as a variable called `explanation` such that the code after your code,

    ```
        least_important_feature = min(
            explanation.local_exp, key=explanation.local_exp.get
        )
    ```

    runs without error and the function ultimately returns the key associated
    with the least important feature.

    Only edit the code **inside** the marked area. Partial credit will be
    awarded for code that does not pass the unit test.

    Returns:
        The key of the least important feature (should be 1 if correct).
    """
    x, y = generate_challenge_dataset(n_useless_features=1)

    x_train, x_test, y_train, _ = train_test_split(
        x, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=100, max_depth=15, random_state=42
    )

    clf.fit(x_train, y_train)

    explain_index = 200
    num_features = x.shape[1]
    feature_names = [str(idx) for idx in range(1, num_features + 1)]

    explainer = lime.lime_tabular.LimeTabularExplainer(
        x,
        mode="classification",
        feature_names=feature_names,
        class_names=["y=0", "y=1"],
        verbose=False,
        discretize_continuous=False,
    )

    # **** Start of your code *************************************************

    # **** End of your code ***************************************************

    least_important_feature = min(
        explanation.local_exp, key=explanation.local_exp.get
    )

    return least_important_feature


if __name__ == "__main__":
    # Run from the repository root to print the least important feature key.
    least_important_feature = problem_01()
    print(f"Least important feature is {least_important_feature}")
