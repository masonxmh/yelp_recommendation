"""
Method Description:
The main idea for this recommendation system is based on feature augmentation hybrid model, the model include all the
prediction result from collaborative filtering recommendation system and content based recommendation system:
Feature Selection:
For content based model:
Instead of using feature directed from the support files, I also performed some feature engineering. I calculated the
difference of each business between the average business rating, also the user rating difference between the user
rating, the review number variance and the standard deviation of the registration date.
For collaborative filtering model: user based, item based(both co_item pearson and all item pearson) model based(svd,
coclustering) content based: xgboost, linear regression, decision tree regression, random forest regression
Since the recommendation system is based on different features during training process, so instead of stacking all model
result only I also include the features of CF neighbours number and all features derived from the support files.
Combine all the prediction result with the user and business features as the train features for the meta_model.

Error Distribution:
>=0 and <1:  102750
>=1 and <2:  32278
>=2 and <3:  6189
>=3 and <4:  827
>=4:  0

RMSE:
0.9754015699641246

Execution Time:
411.47315311431885s


# Title : competition
# Description : Hybrid recommendation system
# Author : Mason(Mohan) Xing
# Due Date : May-04-2022
# Version : 2.0 (Initial Draft) feature engineering
# Usage : /opt/spark/spark-3.1.2-bin-hadoop3.2/bin/spark-submit \
spark-submit competition.py <folder_path> <test_file_name> <output_file_name>


"""

import sys
import os
import time
from pyspark import SparkContext, SparkConf
import json
import pandas as pd
import numpy as np
from math import sqrt
from datetime import datetime, timedelta
import statistics

from surprise.reader import Reader
from surprise.dataset import Dataset
from surprise.prediction_algorithms.matrix_factorization import SVD
from surprise import CoClustering

from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import pickle
import csv


# read json file
def read_json(sc, path, file_name):
    file_path = os.path.join(path, file_name)
    raw_rdd = sc.textFile(file_path).map(lambda x: json.loads(x))
    return raw_rdd


def get_uid_unique(data_rdd):
    unique_uid_rdd = data_rdd.map(lambda x: (x[0], (x[1], x[2]))).keys().distinct().map(lambda x: (x, ()))
    return unique_uid_rdd


def get_bid_unique(data_rdd):
    unique_bid_rdd = data_rdd.map(lambda x: (x[1], (x[0], x[2]))).keys().distinct().map(lambda x: (x, ()))
    return unique_bid_rdd


# ========================================= Business Feature Functions=================================================
# read business.json, extract business.json features
def get_price_range(dict_a):
    if dict_a:
        if dict_a.get('RestaurantsPriceRange2'):
            return float(dict_a.get('RestaurantsPriceRange2'))
        else:
            return
    else:
        return


def get_duration(duration_str):
    FMT = '%H:%M'
    d_str = duration_str.lstrip("'").rstrip("'").split('-')
    if datetime.strptime(d_str[1], FMT) > datetime.strptime(d_str[0], FMT):
        t_delta = datetime.strptime(d_str[1], FMT) - datetime.strptime(d_str[0], FMT)
    else:
        t_delta = datetime.strptime(d_str[1], FMT) + timedelta(hours=24) - datetime.strptime(d_str[0], FMT)
    secs = t_delta.total_seconds()
    hours = secs / 3600
    return hours


def get_hours(hour_dict):
    if hour_dict:
        weekday_hours = 0
        weekend_hours = 0
        weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
        for key, value in hour_dict.items():
            if key in weekdays:
                weekday_hours += get_duration(hour_dict.get(key))
            else:
                weekend_hours += get_duration(hour_dict.get(key))
        return weekday_hours, weekend_hours
    else:
        return None, None


def business_json_extract(sc, bids, path):
    """
    :param sc: (spark conf)
    :param bids: (rdd)
    :param path: (string) folder path
    :return: (rdd)  # (bid, (bid_rating, bid_ave_diff, bid_rev_num, bid_rev_var, bid_open, bid_price, \
    bid_weekday_hrs, bid_weekend_hrs))
    """
    raw_rdd = read_json(sc, path, 'business.json')
    data_rdd = raw_rdd \
        .map(lambda x: (x['business_id'], ((x['stars'], x['review_count'], x['is_open'],
                                            get_price_range(x['attributes'])) + get_hours(x['hours']))))
    # calculate all business average rating
    ave_bid_rating = data_rdd.mapValues(lambda v: v[0]).values().mean()
    ave_bid_review = data_rdd.mapValues(lambda v: v[1]).values().mean()
    join_rdd = bids.leftOuterJoin(data_rdd)
    f_rdd = join_rdd.mapValues(lambda v: v[1])
    # (bid, (bid_rating, bid_rev_num, bid_open, bid_price, bid_weekday_hrs, bid_weekend_hrs))
    f_rdd1 = f_rdd.mapValues(
        lambda v: (v[0], v[0] - ave_bid_rating, v[1], (v[1] - ave_bid_review) ** 2, v[2], v[3], v[4], v[5]))
    return f_rdd1


# read photo.json, extract photo.json features
def check_num(num):
    if num:
        return num
    else:
        return None


def photo_json_extract(sc, bids, path):
    raw_rdd = read_json(sc, path, 'photo.json')
    f_rdd = raw_rdd.map(lambda x: (x['business_id'], 1)).reduceByKey(lambda a, b: a + b)
    f_rdd1 = bids.leftOuterJoin(f_rdd).mapValues(lambda v: v[1])
    f_rdd2 = f_rdd1.map(lambda x: (x[0], check_num(x[1])))
    return f_rdd2


# read checkin.json, extract features
def get_checkin(t):
    if t:
        return sum(list(t.values()))
    else:
        return


# read checkin.json, extract features
def checkin_json_extract(sc, bids, path):
    raw_rdd = read_json(sc, path, 'checkin.json')
    data_rdd = raw_rdd.map(lambda x: (x['business_id'], x['time']))
    join_rdd = bids.leftOuterJoin(data_rdd)
    f_rdd = join_rdd.mapValues(lambda v: v[1])
    f_rdd1 = f_rdd.mapValues(lambda v: get_checkin(v))
    return f_rdd1


# extract all features related to business:
def business_feature_extract(sc, data_rdd, path):
    bids = data_rdd.map(lambda x: (x[1], (x[0], x[2]))).keys().distinct().map(lambda x: (x, ()))
    business_f_rdd = business_json_extract(sc, bids, path)
    photo_f_rdd = photo_json_extract(sc, bids, path)
    checkin_f_rdd = checkin_json_extract(sc, bids, path)

    temp_rdd = business_f_rdd.join(photo_f_rdd)
    # join photo
    temp_rdd1 = temp_rdd.mapValues(lambda v: v[0] + (v[1],))
    # join checkin
    temp_rdd2 = temp_rdd1.join(checkin_f_rdd)
    temp_rdd3 = temp_rdd2.mapValues(lambda v: v[0] + (v[1],))
    # (bid, (bid_rating, bid_ave_diff, bid_rev_num, bid_rev_var, bid_open, bid_price, bid_weekday_hrs, bid_weekend_hrs,
    # photo_num, checkin_num))
    return temp_rdd3


# ===============================================User Feature Functions=================================================
def get_user_time(date_str):
    FMT = '%Y-%m-%d'
    date_str_now = '2022-01-01'
    since = datetime.strptime(date_str, FMT)
    date_now = datetime.strptime(date_str_now, FMT)
    t_delta = date_now - since
    days = t_delta.days
    return days


def user_json_extract(sc, data_rdd, path):
    uids = data_rdd.map(lambda x: (x[0], (x[1], x[2]))).keys().distinct().map(lambda x: (x, ()))
    raw_rdd = read_json(sc, path, 'user.json')
    temp_rdd = raw_rdd.map(lambda x: (x['user_id'], (x['average_stars'], x['review_count'],
                                                     get_user_time(x['yelping_since']), len(x['friends']),
                                                     x['useful'], x['funny'], x['cool'], x['fans'],
                                                     x['compliment_hot'], x['compliment_more'], x['compliment_profile'],
                                                     x['compliment_cute'], x['compliment_list'], x['compliment_note'],
                                                     x['compliment_plain'], x['compliment_cool'], x['compliment_funny'],
                                                     x['compliment_writer'], x['compliment_photos'])))
    join_rdd = uids.leftOuterJoin(temp_rdd)
    f_rdd = join_rdd.mapValues(lambda v: v[1])
    # calculate all user average rating
    ave_uid_rating = f_rdd.mapValues(lambda v: v[0]).values().mean()
    # calculate average review num of all users
    ave_uid_rev = f_rdd.mapValues(lambda v: v[1]).values().mean()
    f_rdd1 = f_rdd.mapValues(
        lambda v: ((v[0], v[0] - ave_uid_rating, v[1], (v[1] - ave_uid_rev) ** 2, v[2], sqrt(v[2])) + v[3:]))
    # (uid, (uid_rating, uid_ave_diff, uid_rev_num, uid_rev_variance, uid_register, uid_register_var, uid_friends,
    # uid_useful, uid_funny, uid_cool, uid_fans, uid_compliment))
    return f_rdd1


# ===============================================Merge Feature Functions================================================
def merge_features(data_rdd, bid_f_rdd, uid_f_rdd):
    """
    :param data_rdd: (rdd)
    :param bid_f_rdd: (rdd)
    :param uid_f_rdd: (rdd)
    :return: (rdd)      ((uid,bid),rating, bid_rating, bid_ave_diff, bid_rev_num, bid_rev_var, bid_open, bid_price,
    # bid_weekday_hrs, bid_weekend_hrs, photo_num, checkin_num,
    # uid_rating, uid_ave_diff, uid_rev_num, uid_rev_var, uid_register, uid_register_sqrt, uid_friends,
    # uid_useful, uid_funny, uid_cool, uid_fans, uid_compliment
    """
    data_rdd1 = data_rdd.map(lambda x: (x[1], (x[0], x[2])))
    b_merge_rdd = data_rdd1.leftOuterJoin(bid_f_rdd)
    b_merge_rdd1 = b_merge_rdd.map(lambda x: (x[0],) + x[1][0] + x[1][1])
    b_merge_rdd2 = b_merge_rdd1.map(lambda x: (x[1], (x[0],) + x[2:]))
    u_merge_rdd = b_merge_rdd2.leftOuterJoin(uid_f_rdd)
    u_merge_rdd1 = u_merge_rdd.mapValues(lambda v: v[0] + v[1])
    u_merge_rdd2 = u_merge_rdd1.map(lambda x: (x[0],) + x[1])
    # convert key to (uid, bid)
    u_merge_rdd3 = u_merge_rdd2.map(lambda x: ((x[0], x[1]), x[2:]))

    return u_merge_rdd3


def rdd_to_df(f_rdd):
    rdd_dict = f_rdd.collectAsMap()
    df = pd.DataFrame.from_dict(rdd_dict, orient='index')
    df_new = df.rename(columns={0: "stars", 1: "bid_rating", 2: "bid_ave_diff", 3: "bid_rev_num", 4: "bid_rev_var",
                                5: "bid_open", 6: "bid_price", 7: "bid_weekday_hrs", 8: "bid_weekend_hrs",
                                9: "bid_photo", 10: "bid_checkin",
                                11: "uid_rating", 12: "uid_ave_diff", 13: "uid_rev_num", 14: "uid_rev_var",
                                15: "uid_register", 16: "uid_register_sqrt", 17: "uid_friends",
                                18: "uid_useful", 19: "uid_funny", 20: "uid_cool", 21: "uid_fans", 22: "uid_chot",
                                23: "uid_cmore",
                                24: "uid_cprofile", 25: "uid_ccute", 26: "uid_clist", 27: "uid_cnote", 28: "uid_cplain",
                                29: "uid_ccool", 30: "uid_ccfunny", 31: "uid_cwriter", 32: "uid_cphotos"})
    return df_new


# ===========================================item based Pearson CF======================================================
def co_rating(bid, neighbor_id, selected_users, i_matrix):
    target_sum = 0
    neighbor_sum = 0

    w_numerator = 0
    target_norm_square_sum = 0
    neighbor_norm_square_sum = 0
    # calculate average
    if len(selected_users) == 0:
        return
    else:
        for user in selected_users:
            target_sum += i_matrix.get(bid).get(user)[0]
            neighbor_sum += i_matrix.get(neighbor_id).get(user)[0]
        bid_co_rating_ave = target_sum / len(selected_users)
        neighbor_rating_ave = neighbor_sum / len(selected_users)
        for user in selected_users:
            norm_target_rating = (i_matrix.get(bid).get(user)[0] - bid_co_rating_ave)
            norm_neighbor_rating = (i_matrix.get(neighbor_id).get(user)[0] - neighbor_rating_ave)
            # calculate numerator
            w_numerator += norm_target_rating * norm_neighbor_rating
            # calculate denominator
            target_norm_square_sum += norm_target_rating ** 2
            neighbor_norm_square_sum += norm_neighbor_rating ** 2
        if w_numerator == 0:
            return
        else:
            w_denorm = sqrt(target_norm_square_sum) * sqrt(neighbor_norm_square_sum)
            if w_denorm == 0:
                return
            else:
                return w_numerator / w_denorm


def all_rating(bid, neighbor_id, selected_users, i_matrix):
    w_numerator = 0
    target_norm_square_sum = 0
    neighbor_norm_square_sum = 0
    if len(selected_users) == 0:
        return
    else:
        for user in selected_users:
            norm_target_rating = i_matrix.get(bid).get(user)[1]
            norm_neighbor_rating = i_matrix.get(neighbor_id).get(user)[1]
            # calculate numerator
            w_numerator += norm_target_rating * norm_neighbor_rating
            # calculate denominator
            target_norm_square_sum += norm_target_rating ** 2
            neighbor_norm_square_sum += norm_neighbor_rating ** 2
        if w_numerator == 0:
            return
        else:
            w_denorm = sqrt(target_norm_square_sum) * sqrt(neighbor_norm_square_sum)
            if w_denorm == 0:
                return
            else:
                return w_numerator / w_denorm


def get_similarity(uid, bid, neighbor, penalty, i_matrix, ub_table):
    sim_dict = {}
    bid_users = set(i_matrix.get(bid).keys())
    neighbor_users = set(i_matrix.get(neighbor).keys())
    common_users = bid_users.intersection(neighbor_users)
    if len(common_users) == 0:
        sim_dict['all_pearson'] = None
        sim_dict['co_pearson'] = None
    else:
        selected_users = []
        for cu in common_users:
            cu_items = ub_table.get(cu)
            uid_items = ub_table.get(uid)
            common_bids = cu_items.intersection(uid_items)
            if len(common_bids) >= penalty:
                selected_users.append(cu)

        sim_dict['all_pearson'] = all_rating(bid, neighbor, selected_users, i_matrix)
        sim_dict['co_pearson'] = co_rating(bid, neighbor, selected_users, i_matrix)

    return sim_dict


def pred_pearson(bid, uid, i_matrix, b_stats_dict, ws, k, mink, rho=None):
    ws_sort = dict(sorted(ws.items(), key=lambda x: x[1], reverse=True))
    ws_pred = list(ws_sort.items())
    ws_pred = [v for v in ws_pred if v[1] > 0]
    ws_pred = ws_pred[:k]

    if len(ws_pred) == 0 or len(ws_pred) < mink:
        return b_stats_dict.get(bid)[2]
    else:
        p_numerator = 0
        p_denorm = 0

        if rho:
            ws_pred = [(v[0], v[1] * abs(v[1]) ** (rho - 1)) for v in ws_pred]

        for w in ws_pred:
            p_numerator += i_matrix.get(w[0][1]).get(uid)[0] * w[1]
            p_denorm += abs(w[1])

        rating = p_numerator / p_denorm
        return min(max(1.0, rating), 5.0)


def item_cf(uid, bid, i_matrix, ub_table, b_stats_dict, penalty):
    ws = {}
    neighbors = ub_table.get(uid)
    for neighbor in neighbors:
        ws[(bid, neighbor)] = get_similarity(uid, bid, neighbor, penalty, i_matrix, ub_table)

    # all rating pearson
    all_rating_ws = {k: v['all_pearson'] for k, v in ws.items() if v['all_pearson'] is not None}
    co_rating_ws = {k: v['co_pearson'] for k, v in ws.items() if v['co_pearson'] is not None}

    all_pred = pred_pearson(bid, uid, i_matrix, b_stats_dict, all_rating_ws, k=60, mink=10, rho=None)
    co_pred = pred_pearson(bid, uid, i_matrix, b_stats_dict, co_rating_ws, k=60, mink=10, rho=None)

    return [all_pred, co_pred]


def item_pred(uid, bid, s_ave, i_matrix, ub_table, u_stats_dict, b_stats_dict):
    if b_stats_dict.get(bid) is None:
        if u_stats_dict.get(uid):
            #             rating = user_stats_dict.get(uid)[0]  # [0]average, [1]median
            rating = [s_ave] * 2
        else:
            rating = [s_ave] * 2
    else:
        # user not in matrix
        if u_stats_dict.get(uid) is None:
            # user not in table then return current business average
            rating = [b_stats_dict.get(bid)[2]] * 2  # [2]average, [3]median
        else:
            rating = item_cf(uid, bid, i_matrix, ub_table, b_stats_dict, penalty=0)

    return rating


# ===========================================User Based Pearson CF======================================================
def user_co_rating(uid, neighbor_uid, common_bids, neighbor_ave_dict, u_matrix):
    target_sum = 0
    neighbor_sum = 0

    w_numerator = 0
    target_norm_square_sum = 0
    neighbor_norm_square_sum = 0
    # calculate average
    for cb in common_bids:
        target_sum += u_matrix.get(uid).get(cb)
        neighbor_sum += u_matrix.get(neighbor_uid).get(cb)
    uid_rating_ave = target_sum / len(common_bids)
    neighbor_rating_ave = neighbor_sum / len(common_bids)
    neighbor_ave_dict[neighbor_uid] = neighbor_rating_ave

    for cb in common_bids:
        norm_target_rating = (u_matrix.get(uid).get(cb) - uid_rating_ave)
        norm_neighbor_rating = (u_matrix.get(neighbor_uid).get(cb) - neighbor_rating_ave)
        # calculate numerator
        w_numerator += norm_target_rating * norm_neighbor_rating
        # calculate denominator
        target_norm_square_sum += norm_target_rating ** 2
        neighbor_norm_square_sum += norm_neighbor_rating ** 2
    if w_numerator == 0:
        return
    else:
        w_denorm = sqrt(target_norm_square_sum) * sqrt(neighbor_norm_square_sum)
        if w_denorm == 0:
            return
        else:
            return w_numerator / w_denorm


def get_user_similarity(uid, bid, neighbor, neighbor_ave_dict, u_matrix):
    sim_dict = {}
    # get common business
    uid_businesses = set(u_matrix.get(uid).keys())
    neighbor_businesses = set(u_matrix.get(neighbor).keys())
    common_businesses = uid_businesses.intersection(neighbor_businesses)

    if len(common_businesses) == 0:
        sim_dict['co_pearson'] = None
    else:
        sim_dict['co_pearson'] = user_co_rating(uid, neighbor, common_businesses, neighbor_ave_dict, u_matrix)
    return sim_dict


def pred_user_pearson(uid, bid, u_matrix, u_stats_dict, b_stats_dict, ws, neighbor_ave_dict, k, mink, rho=None):
    ws_sort = dict(sorted(ws.items(), key=lambda x: x[1], reverse=True))
    ws_pred = list(ws_sort.items())
    ws_pred = [v for v in ws_pred if v[1] > 0]
    ws_pred = ws_pred[:k]

    if len(ws_pred) == 0 or len(ws_pred) < mink:
        return b_stats_dict.get(bid)[2]
    else:
        p_numerator = 0
        p_denorm = 0

        if rho:
            ws_pred = [(v[0], v[1] * abs(v[1]) ** (rho - 1)) for v in ws_pred]

        for w in ws_pred:
            p_numerator += (u_matrix.get(w[0][1]).get(bid) - neighbor_ave_dict.get(w[0][1])) * w[1]
            p_denorm += abs(w[1])

        rating = u_stats_dict.get(uid)[0] + p_numerator / p_denorm
        return min(max(1.0, rating), 5.0)


def user_cf(uid, bid, u_matrix, bu_table, u_stats_dict, b_stats_dict):
    ws = {}
    neighbor_ave_dict = {}
    neighbors = bu_table.get(bid)
    for neighbor in neighbors:
        ws[(uid, neighbor)] = get_user_similarity(uid, bid, neighbor, neighbor_ave_dict, u_matrix)
    co_rating_ws = {k: v['co_pearson'] for k, v in ws.items() if v['co_pearson'] is not None}

    rating = pred_user_pearson(uid, bid, u_matrix, u_stats_dict, b_stats_dict,
                               co_rating_ws, neighbor_ave_dict, k=80, mink=10, rho=None)
    return rating


def user_pred(uid, bid, s_ave, u_matrix, bu_table, u_stats_dict, b_stats_dict):
    if b_stats_dict.get(bid) is None:
        if u_stats_dict.get(uid):
            #             rating = user_stats_dict.get(uid)[0]  # [0]average, [1]median
            rating = s_ave
        else:
            rating = s_ave
    else:
        # user not in matrix
        if u_stats_dict.get(uid) is None:
            # user not in table then return current business average
            rating = b_stats_dict.get(bid)[2]  # [2]average, [3]median
        else:
            rating = user_cf(uid, bid, u_matrix, bu_table, u_stats_dict, b_stats_dict)

    return rating


# function get uid, bid, neighbors info in train set
def get_train_info(uid, bid, u_stats, b_stats):
    result = [0] * 4
    if uid in set(u_stats.keys()):
        result[0] = 1
        result[2] = u_stats.get(uid)[2]
    else:
        result[0] = 0
        result[2] = 0
    if bid in set(b_stats.keys()):
        result[1] = 1
        result[3] = b_stats.get(bid)[1]
    else:
        result[1] = 0
        result[3] = 0
    return result


# ===========================================Model Based CF============================================================
# uidbids is a list of index from train_original_df, val_original_df, test_original_df
def cf_prediction(uid_bids, model):
    pred = []
    for uid_bid in uid_bids:
        pred.append(model.predict(uid_bid[0], uid_bid[1]).est)
    return pred


def output(output_file, data):
    header = ['user_id', 'business_id', 'prediction']
    with open(output_file, 'w', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        # write the header
        writer.writerow(header)
        # write the data
        writer.writerows(data)
        f.close()


def check(test_rdd, pred_rdd):
    pred_rdd = pred_rdd.map(lambda x: ((x[0], x[1]), x[2])).persist()
    test_rdd = test_rdd.map(lambda x: ((x[0], x[1]), x[2])).persist()

    combine_rdd = pred_rdd.join(test_rdd)
    error_sum = combine_rdd.mapValues(lambda v: (v[0] - v[1]) ** 2).values().sum()
    dist_rdd = combine_rdd.mapValues(lambda v: abs(v[0] - v[1]))
    print('Error Distribution:')
    print('>=0 and <1: ', dist_rdd.filter(lambda x: x[1] < 1).count())
    print('>=1 and <2: ', dist_rdd.filter(lambda x: 1 <= x[1] < 2).count())
    print('>=2 and <3: ', dist_rdd.filter(lambda x: 2 <= x[1] < 3).count())
    print('>=3 and <4: ', dist_rdd.filter(lambda x: 3 <= x[1] < 4).count())
    print('>=4: ', pred_rdd.filter(lambda x: x[1] >= 4).count())
    count = combine_rdd.count()
    rmse = sqrt(error_sum / count)
    print("\n")
    print("RMSE is: ", rmse)


def main():
    conf = SparkConf() \
        .setAppName('competition') \
        .setMaster("local[*]")
    # .set("spark.executor.memory", "4g") \
    # .set("spark.driver.memory", "4g")

    sc = SparkContext(conf=conf)
    sc.setLogLevel("ERROR")

    # assign input/output file path
    folder_path = sys.argv[1]
    test_file = sys.argv[2]
    output_file = sys.argv[3]

    train_file = os.path.join(folder_path, 'yelp_train.csv')
    train_raw_rdd = sc.textFile(train_file)
    train_header = train_raw_rdd.first()
    train_rdd = train_raw_rdd.filter(lambda line: line != train_header). \
        map(lambda x: x.split(",")).map(lambda line: (line[0], line[1], float(line[2]))).cache()

    # load test file
    test_raw_rdd = sc.textFile(test_file)
    test_header = test_raw_rdd.first()
    test_rdd = test_raw_rdd.filter(lambda line: line != test_header). \
        map(lambda x: x.split(",")).map(lambda line: (line[0], line[1], None)).cache()

    # get bid features
    tr_business_features_rdd = business_feature_extract(sc, train_rdd, folder_path)
    ts_business_features_rdd = business_feature_extract(sc, test_rdd, folder_path)
    # get uid features
    tr_user_features_rdd = user_json_extract(sc, train_rdd, folder_path)
    ts_user_features_rdd = user_json_extract(sc, test_rdd, folder_path)
    # merge all features
    tr_features_rdd = merge_features(train_rdd, tr_business_features_rdd, tr_user_features_rdd).cache()
    ts_features_rdd = merge_features(test_rdd, ts_business_features_rdd, ts_user_features_rdd).cache()
    # convert rdd to df
    train_original_df = rdd_to_df(tr_features_rdd)
    test_original_df = rdd_to_df(ts_features_rdd)

    cf_train_df = train_original_df[['stars']]
    cf_train_df.index = pd.MultiIndex.from_tuples(cf_train_df.index, names=['user_id', 'business_id'])
    cf_train_df.reset_index(inplace=True)

    reader = Reader(rating_scale=(1, 5))
    train_Dataset = Dataset.load_from_df(cf_train_df[['user_id', 'business_id', 'stars']], reader)
    trainset = train_Dataset.build_full_trainset()

    svd_optimized = SVD(n_factors=50, n_epochs=25, lr_all=0.01, reg_all=0.2, random_state=42)
    svd_optimized = svd_optimized.fit(trainset)
    svd_test_pred = cf_prediction(list(test_original_df.index), svd_optimized)

    cocluster_optimized = CoClustering(n_cltr_u=3, n_cltr_i=3, n_epochs=30)
    cocluster_optimized = cocluster_optimized.fit(trainset)
    cocluster_test_pred = cf_prediction(list(test_original_df.index), cocluster_optimized)

    # ==================================================================================================================
    star_ave = train_rdd.map(lambda x: x[2]).mean()
    # bid stats rdd
    bid_stats_rdd = train_rdd.map(lambda x: (x[1], x[2])).groupByKey().sortByKey() \
        .mapValues(lambda v: (sum(v), len(v), sum(v) / len(v), statistics.median(v)))
    bid_stats_dict = sc.broadcast(bid_stats_rdd.collectAsMap()).value

    # ('U1', ['B1', 'B2', 'B4'])
    uid_bids_rdd = train_rdd.map(lambda x: (x[0], x[1])).groupByKey().sortByKey().mapValues(set)
    uid_bids_table = sc.broadcast(uid_bids_rdd.collectAsMap()).value

    # rdd in business user star form
    matrix_rdd = train_rdd.map(lambda x: (x[1], (x[0], x[2]))).groupByKey().sortByKey() \
        .map(lambda x: (x[0], sorted(list(x[1]), key=lambda y: y[0]))) \
        .map(lambda x: (x[0], list(map(lambda y: (y[0], [y[1], y[1] - bid_stats_dict.get(x[0])[2]]), x[1])))) \
        .mapValues(lambda v: dict(v))
    matrix = sc.broadcast(matrix_rdd.collectAsMap()).value

    # user_stats: # ('U1': (2.0, 2.0)) ave median
    user_stats_rdd = train_rdd.map(lambda x: (x[0], x[2])).groupByKey().sortByKey() \
        .mapValues(lambda v: (sum(v) / len(v), statistics.median(v), len(v)))
    user_stats_dict = sc.broadcast(user_stats_rdd.collectAsMap()).value

    # star_ave = train_rdd.map(lambda x: x[2]).mean()
    # ('B1', ['U1', 'U2', 'U4'])
    bid_uids_rdd = train_rdd.map(lambda x: (x[1], x[0])).groupByKey().sortByKey().mapValues(set)
    bid_uids_table = sc.broadcast(bid_uids_rdd.collectAsMap()).value

    # rdd in business user star form
    u_matrix_rdd = train_rdd.map(lambda x: (x[0], (x[1], x[2]))).groupByKey().sortByKey() \
        .map(lambda x: (x[0], sorted(list(x[1]), key=lambda y: y[0]))) \
        .mapValues(lambda v: dict(v))
    u_matrix = sc.broadcast(u_matrix_rdd.collectAsMap()).value

    ts_pearson_pred = ts_features_rdd.map(lambda x: (get_train_info(x[0][0], x[0][1], user_stats_dict, bid_stats_dict) +
                                                     item_pred(x[0][0], x[0][1], star_ave, matrix, uid_bids_table,
                                                               user_stats_dict, bid_stats_dict)
                                                     + [user_pred(x[0][0], x[0][1], star_ave, u_matrix, bid_uids_table,
                                                                  user_stats_dict, bid_stats_dict)])).collect()

    X_train = train_original_df.drop(columns=['stars'])
    y_train = train_original_df.stars.ravel()

    X_test = test_original_df.drop(columns=['stars'])
    y_test = test_original_df.stars.ravel()

    # fit missing data
    imp_mean = SimpleImputer(missing_values=np.nan, strategy='mean')
    imp_mean.fit(X_train)
    X_tr = imp_mean.transform(X_train)
    X_ts = imp_mean.transform(X_test)
    X_ts = pd.DataFrame(X_ts, columns=X_test.columns, index=X_test.index)
    # XGBoost
    pipe = Pipeline(steps=[('scaler', MinMaxScaler()),
                           ('regressor', xgb.XGBRegressor(colsample_bytree=0.6,
                                                          learning_rate=0.1,
                                                          max_depth=6,
                                                          n_estimators=240,
                                                          reg_alpha=20,
                                                          seed=27,
                                                          n_jobs=-1))])
    XGBR_optimised = pipe.fit(X_tr, y_train)
    XGB_test_pred = XGBR_optimised.predict(X_ts)

    # Linear Reg
    pipe2 = Pipeline(steps=[
        ('scaler', MinMaxScaler()),
        ('model', LinearRegression(n_jobs=-1))])
    lr_optimised = pipe2.fit(X_tr, y_train)
    lr_test_pred = lr_optimised.predict(X_ts)
    # decision tree
    pipe3 = Pipeline(steps=[
        ('scaler', MinMaxScaler()),
        ('model', DecisionTreeRegressor(max_depth=4,
                                        max_features='auto',
                                        max_leaf_nodes=None,
                                        min_samples_leaf=1,
                                        min_weight_fraction_leaf=0.005,
                                        random_state=42,
                                        splitter='best'
                                        ))])
    dtr_optimised = pipe3.fit(X_tr, y_train)
    dtr_test_pred = dtr_optimised.predict(X_ts)
    # random Forest
    pipe4 = Pipeline(steps=[
        ('scaler', MinMaxScaler()),
        ('model', RandomForestRegressor(n_estimators=50,
                                        max_features='auto',
                                        max_depth=10,
                                        bootstrap=True,
                                        min_samples_split=5,
                                        min_samples_leaf=4,
                                        random_state=42,
                                        n_jobs=-1))])

    rdf_optimised = pipe4.fit(X_tr, y_train)
    rdf_test_pred = rdf_optimised.predict(X_ts)

    meta_test = pd.DataFrame(ts_pearson_pred, columns=['uid_in', 'bid_in', 'uid_neighbours', 'bid_neighbours',
                                                       'all_item', 'co_item', 'user'], index=X_test.index)
    meta_test['svd'] = svd_test_pred
    meta_test['coclustering'] = cocluster_test_pred
    meta_test['xgb'] = XGB_test_pred
    meta_test['lr'] = lr_test_pred
    meta_test['decisionTree'] = dtr_test_pred
    meta_test['randomForest'] = rdf_test_pred
    meta_test['true'] = y_test

    meta_test_feature_df = pd.concat([pd.DataFrame(X_ts), meta_test], axis=1)

    X_test = meta_test_feature_df.drop(columns=['true'])
    # y_test = meta_test_feature_df.true.ravel()

    filename = 'model.md'
    loaded_model = pickle.load(open(filename, 'rb'))
    result = loaded_model.predict(X_test)
    # predict result
    pred_rdd = sc.parallelize(list(zip(list(X_test.index), result))) \
        .map(lambda x: (x[0][0], x[0][1], min(max(1.0, x[1]), 5.0))).cache()

    # output result
    # val_file = os.path.join(folder_path, 'yelp_val.csv')
    # val_raw_rdd = sc.textFile(val_file)
    # val_header = val_raw_rdd.first()
    # val_rdd = val_raw_rdd.filter(lambda line: line != val_header). \
    #     map(lambda x: x.split(",")).map(lambda line: (line[0], line[1], float(line[2])))
    # check(val_rdd, pred_rdd)

    # save result
    result = pred_rdd.collect()
    output(output_file, result)
    sc.stop()


if __name__ == '__main__':
    start_time = time.time()
    main()
    end_time = time.time()
    run_time = end_time - start_time
    print(f'Duration:{run_time}')
    sys.exit()
