SELECT t.`hash` AS txhash, t.block_timestamp, t.block_number
FROM `bigquery-public-data.crypto_bitcoin.transactions` t
WHERE t.block_timestamp_month BETWEEN DATE(2015,12,1) AND DATE(2018,1,1)
