# Milestone 1 sanity checks

- **n_persons**: 2058
- **n_persons_in_persons_table**: 2058
- **n_products**: 40
- **rows_per_person**: [40]
- **n_rows**: 82320
- **price_min**: 0.0
- **price_max**: 59.98
- **price_median**: 5.85
- **n_distinct_prices**: 349
- **share_zero_price**: 0.09098639455782313
- **zero_price_rows_per_person**: {0: 49, 1: 198, 2: 319, 3: 467, 4: 422, 5: 294, 6: 163, 7: 83, 8: 43, 9: 13, 10: 4, 11: 2, 13: 1}
- **buy_rate_w3**: 0.43052721088435375
- **buy_rate_w4**: 0.4409863945578231
- **ref_price_range**: [0.88, 29.99]
- **test_retest_agreement**: 0.8389091350826045
- **test_retest_agreement_free**: 0.8841121495327103
- **test_retest_agreement_paid**: 0.8343846051049044
- **test_retest_balanced_accuracy**: 0.8372197779974708
- **person_buy_rate_quantiles**: {0.0: 0.0, 0.1: 0.225, 0.25: 0.3, 0.5: 0.425, 0.75: 0.55, 0.9: 0.65, 1.0: 1.0}
- **person_retest_agreement_quantiles**: {0.0: 0.35, 0.1: 0.7, 0.5: 0.85, 0.9: 0.95, 1.0: 1.0}
- **n_person_items_rows**: 1166236
- **n_persona_item_columns**: 634
- **n_trait_scores**: 78
- **n_hb_rows**: 115260
- **build_seconds**: 2.4

## Buy rate by price bucket (wave 3 ground truth)

| price_bucket   |     n |   buy_rate_w3 |   buy_rate_w4 |   retest_agreement |
|:---------------|------:|--------------:|--------------:|-------------------:|
| (-0.01, 0.0]   |  7490 |        0.8031 |        0.8095 |             0.8841 |
| (0.0, 1.0]     |  3866 |        0.7131 |        0.7292 |             0.8583 |
| (1.0, 2.0]     |  7348 |        0.6749 |        0.681  |             0.8502 |
| (2.0, 5.0]     | 17858 |        0.5662 |        0.5798 |             0.8153 |
| (5.0, 10.0]    | 22229 |        0.3237 |        0.336  |             0.817  |
| (10.0, 20.0]   | 14351 |        0.2313 |        0.2424 |             0.8355 |
| (20.0, 40.0]   |  7283 |        0.1232 |        0.1285 |             0.8845 |
| (40.0, 60.0]   |  1895 |        0.0987 |        0.0945 |             0.9082 |

## Buy rate by price level (price / reference price)

|   price_ratio |    n |   buy_rate_w3 |   retest_agreement |
|--------------:|-----:|--------------:|-------------------:|
|           0   | 7490 |        0.8031 |             0.8841 |
|           0.2 | 7396 |        0.7035 |             0.8571 |
|           0.4 | 7494 |        0.6242 |             0.8412 |
|           0.6 | 7587 |        0.5491 |             0.8238 |
|           0.8 | 7531 |        0.4788 |             0.8093 |
|           1   | 7467 |        0.3978 |             0.8112 |
|           1.2 | 7527 |        0.3194 |             0.8156 |
|           1.4 | 7370 |        0.2722 |             0.828  |
|           1.6 | 7370 |        0.2176 |             0.843  |
|           1.8 | 7510 |        0.2007 |             0.8525 |
|           2   | 7578 |        0.1692 |             0.8625 |

## Per product (sorted by buy rate)

| product_id   | category                          |   ref_price |   buy_rate_w3 |   buy_rate_free |   retest_agreement |
|:-------------|:----------------------------------|------------:|--------------:|----------------:|-------------------:|
| P05          | Refrigerated Deli Meats           |       29.99 |         0.13  |           0.711 |              0.918 |
| P31          | Light Beer (Low Calorie/Alcohol)  |       20.98 |         0.191 |           0.523 |              0.882 |
| P18          | Baby Milk and Milk Flavoring      |       13.98 |         0.209 |           0.638 |              0.835 |
| P12          | Beer                              |       15.73 |         0.277 |           0.667 |              0.873 |
| P07          | Bottled Water                     |       19.96 |         0.279 |           0.91  |              0.861 |
| P27          | Fruit Drinks                      |        7.27 |         0.301 |           0.632 |              0.843 |
| P23          | Soft Drinks - Low Calorie         |        5.18 |         0.304 |           0.661 |              0.851 |
| P25          | Candy - Non-Chocolate             |        6.48 |         0.315 |           0.815 |              0.85  |
| P16          | Soft Drinks - Carbonated          |        8.26 |         0.321 |           0.76  |              0.867 |
| P30          | Soup                              |        9.97 |         0.329 |           0.789 |              0.842 |
| P35          | Fruit Juice                       |        9.43 |         0.345 |           0.777 |              0.843 |
| P08          | Pet Supplies - Dog Food           |       29.17 |         0.351 |           0.698 |              0.83  |
| P19          | Ground and Whole Bean Coffee      |       13.24 |         0.351 |           0.841 |              0.85  |
| P10          | Lunchmeat - Sliced - Refrigerated |        4.33 |         0.372 |           0.656 |              0.826 |
| P32          | Candy - Chocolate                 |        6.48 |         0.379 |           0.848 |              0.838 |
| P06          | Snacks - Potato Chips             |        5.44 |         0.382 |           0.906 |              0.853 |
| P24          | Paper Towels                      |       22.18 |         0.393 |           0.965 |              0.852 |
| P28          | Snacks - Tortilla Chips           |        5.94 |         0.402 |           0.841 |              0.862 |
| P20          | Frozen Foods                      |       12.98 |         0.414 |           0.786 |              0.818 |
| P26          | Bakery - Fresh Cakes              |        2.68 |         0.414 |           0.719 |              0.828 |
| P15          | Frozen Novelties                  |        6.17 |         0.416 |           0.761 |              0.786 |
| P29          | Refrigerated Bacon                |        4.27 |         0.433 |           0.775 |              0.818 |
| P33          | Batteries                         |       15.97 |         0.442 |           0.964 |              0.841 |
| P03          | Cat Food - Wet Type               |        0.88 |         0.446 |           0.637 |              0.807 |
| P13          | Cereal - Ready to Eat             |        4.93 |         0.457 |           0.821 |              0.834 |
| P21          | Yogurt - Refrigerated             |        5.58 |         0.469 |           0.862 |              0.828 |
| P38          | Frankfurters - Refrigerated       |        3.94 |         0.474 |           0.759 |              0.834 |
| P02          | Pain Remedies - Headache          |       10.97 |         0.477 |           0.933 |              0.824 |
| P39          | Ice Cream                         |        4.18 |         0.489 |           0.792 |              0.811 |
| P37          | Cookies                           |        2.68 |         0.495 |           0.745 |              0.828 |
| P11          | Refrigerated Entrees              |        5.98 |         0.505 |           0.853 |              0.787 |
| P22          | Dairy - Milk - Refrigerated       |        3.92 |         0.509 |           0.82  |              0.862 |
| P01          | Dairy Products                    |        5.28 |         0.524 |           0.912 |              0.848 |
| P36          | Cold Remedies - Adult             |        4.68 |         0.545 |           0.853 |              0.813 |
| P09          | Fresh Fruit                       |        4.74 |         0.551 |           0.926 |              0.848 |
| P04          | Frozen Italian Entrees            |        2.26 |         0.562 |           0.856 |              0.79  |
| P40          | Detergents - Heavy Duty - Liquid  |        9.97 |         0.634 |           0.913 |              0.821 |
| P17          | Toilet Tissue                     |        6.68 |         0.712 |           0.96  |              0.834 |
| P34          | Fresh Eggs                        |        3.18 |         0.799 |           0.906 |              0.88  |
| P14          | Cleaning Supplies                 |        1.54 |         0.821 |           0.93  |              0.844 |
