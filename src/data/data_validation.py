import pandas as pd
import great_expectations as gx

from configs.config import ID_COLUMN, TARGET_COLUMN


def validate_data(df: pd.DataFrame) -> None:

    context = gx.get_context(mode="ephemeral")

    data_source = context.data_sources.add_pandas(
        name="telco_source"
    )

    data_asset = data_source.add_dataframe_asset(
        name="telco_data"
    )

    batch_definition = data_asset.add_batch_definition_whole_dataframe(
        name="full_dataset"
    )

    batch = batch_definition.get_batch(
        batch_parameters={"dataframe": df}
    )

    expectations = [

        gx.expectations.ExpectTableColumnCountToEqual(
            value=21
        ),

        gx.expectations.ExpectColumnValuesToBeUnique(
            column=ID_COLUMN
        ),

        gx.expectations.ExpectColumnValuesToNotBeNull(
            column=ID_COLUMN
        ),

        gx.expectations.ExpectColumnValuesToNotBeNull(
            column=TARGET_COLUMN
        ),

        gx.expectations.ExpectColumnValuesToBeInSet(
            column=TARGET_COLUMN,
            value_set=["Yes", "No"]
        ),

        gx.expectations.ExpectColumnValuesToBeBetween(
            column="tenure",
            min_value=0,
            max_value=72
        ),

        gx.expectations.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges",
            min_value=0
        ),

        gx.expectations.ExpectColumnValuesToBeInSet(
            column="SeniorCitizen",
            value_set=[0, 1]
        ),

        gx.expectations.ExpectColumnValuesToBeInSet(
            column="Contract",
            value_set=[
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )
    ]

    failed_checks = []

    for expectation in expectations:

        result = batch.validate(expectation)

        if not result.success:

            failed_checks.append(str(expectation))

    if failed_checks:

        raise ValueError(
            "Data validation failed:\n"
            + "\n".join(failed_checks)
        )

    print("Data validation passed successfully.")