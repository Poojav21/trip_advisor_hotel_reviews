import pandas as pd

df = pd.read_csv('tripadvisor_hotel_reviews.csv', nrows=5)
print('columns=', df.columns.tolist())
print('shape=', df.shape)
print('dtypes=\n', df.dtypes)
print('sample=', df.head().to_dict(orient='records'))
