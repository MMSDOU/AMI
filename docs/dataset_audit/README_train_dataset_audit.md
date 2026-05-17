# Train Dataset Audit

This records the current FRED train zip audit result for the server training setup.

- `train_good.txt`: train zip files that passed `unzip -t`
- `train_bad.txt`: train zip files that failed `unzip -t`

Only good train zip files should be used for preprocessing and training.
