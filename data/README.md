# Data

`default of credit card clients.xls` is the **Default of Credit Card Clients** dataset
(Yeh, I-Cheng, 2009), from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
(licensed CC BY 4.0, DOI 10.24432/C55S3H). It is included here so the project can be reproduced.

30,000 rows: 23 input features, an ID column, and the target `default payment next month`.
The first row of the sheet holds X1..X23 labels; `src/data.py` reads it with `header=1`.
