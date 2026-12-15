-- First look at question 1: do minor and lost time injuries move together?
-- Injuries per million hours worked, for all US coal mines, by year.
SELECT
    cal_yr,
    round(sum(lost_time_injuries) / sum(hours_worked) * 1e6, 2) AS lost_time_rate,
    round(sum(minor_injuries)     / sum(hours_worked) * 1e6, 2) AS minor_rate,
    round(sum(injuries)           / sum(hours_worked) * 1e6, 2) AS total_rate,
    round(sum(serious_dangers)    / sum(hours_worked) * 1e6, 2) AS serious_dangers_rate
FROM mine_quarter
GROUP BY cal_yr
ORDER BY cal_yr;
