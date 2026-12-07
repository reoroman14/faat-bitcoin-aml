SELECT t.`hash` AS txhash, t.block_timestamp, t.block_number
FROM `bigquery-public-data.crypto_bitcoin.transactions` t
JOIN `sgnn.txid2hash` h ON t.`hash` = h.txhash
WHERE t.block_timestamp_month BETWEEN DATE(2015,12,1) AND DATE(2018,1,1)
