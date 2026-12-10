import key_skew

#check the original answer key
path = "data/closed_ended.parquet"
result = key_skew.dist(path)

#show the counts and percentages
print(result)

