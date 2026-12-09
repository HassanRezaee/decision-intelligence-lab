# Data provenance

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/ .

Official record: https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset .

This package contains a four-column projection of `day.csv` retrieved from the public mirror at https://github.com/danwild/bike-share-prediction/blob/master/Bike-Sharing-Dataset/day.csv (Git blob `d39017f2f1ad2e70a4a854d17aada04d45608575`). The official downloadable archive was inaccessible in the execution environment. The mirror's 731 rows were verified to have contiguous dates from 2011-01-01 to 2012-12-31, original index 1–731, and `casual + registered == cnt`. We retained the original counts and holiday indicator, renamed `dteday` to `date`, dropped other columns, and wrote UTF-8 CSV. No rental counts were interpolated, synthesized or rescaled in the stored data. The retrieved mirror is not independently byte-compared to the official ZIP.

| Contract | Value |
|---|---|
| Rows | 731 |
| Total casual rentals | 620,017 |
| Total registered rentals | 2,672,662 |
| First date | 2011-01-01 |
| Last date | 2012-12-31 |
| SHA-256 of projected CSV | `2105eebca37f014572ebb57384f25ffa86bb5a608c4a022e37828912c179f8f1` |

`date` is the calendar date; `casual` and `registered` are observed daily rental counts; `holiday` is the original 0/1 calendar flag. For training only, divide counts by 100 to obtain block-equivalent demand and discard incomplete Monday–Sunday boundary weeks. The scenarios, allocations and cost results are derived artifacts; the costs and capacities are hypothetical assumptions. No actual customer identifiers are present. This independent study is not affiliated with or endorsed by UCI or Capital Bikeshare. The source data and adapted data retain the attribution requirements of CC BY 4.0. The code license does not replace the data license.
