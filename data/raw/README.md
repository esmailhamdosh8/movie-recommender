# Put the dataset here

Download **MovieLens Latest Small** (`ml-latest-small.zip`) from GroupLens:
https://grouplens.org/datasets/movielens/latest/

Unzip it here, keeping its folder, so the paths are:

    data/raw/ml-latest-small/ratings.csv
    data/raw/ml-latest-small/movies.csv

The project reads those files as-is (`ratings.csv` has columns `userId, movieId, rating, timestamp`
with ratings from 0.5 to 5 in half-star steps; `movies.csv` has `movieId, title, genres` with genres
separated by `|`). The other files in the zip are not used. Nothing needs to be edited by hand.

GroupLens does not allow redistributing the dataset, so keep it out of the repository
(`.gitignore` already does). If you publish your project, cite it:

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
> ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19.
