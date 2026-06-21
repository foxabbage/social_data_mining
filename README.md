# Steam 日级公告影响因果分析脚本

## 目标

把下面三类数据合并为日级面板：

1. SteamDB 导出的在线人数 CSV
2. Steam Review API 的好评/差评标签
3. Steam News API 的公告数据

然后生成：

- `data/players_daily.csv`
- `data/reviews_daily.csv`
- `data/announcements_labeled.csv`
- `data/event_panel.csv`
- `output/figures/*.png`
- `output/tables/did_results.csv`
- `output/tables/sdid_results.csv`

## 推荐运行顺序

```bash
pip install -r requirements.txt

python src/00_make_templates.py

# 编辑 data/games.csv，把 steamdb_csv 路径改成你自己的原始 CSV
# 编辑 data/events.csv，确认事件日期

python src/01_process_steamdb_players.py --games data/games.csv --output data/players_daily.csv
python src/02_collect_review_votes_daily.py --games data/games.csv --output-daily data/reviews_daily.csv
python src/03_collect_announcements.py --games data/games.csv --output data/announcements_raw.csv
python src/04_label_announcements.py --input data/announcements_raw.csv --output data/announcements_labeled.csv
python src/05_build_daily_panel.py --games data/games.csv --events data/events.csv --players data/players_daily.csv --reviews data/reviews_daily.csv --announcements data/announcements_labeled.csv --output data/event_panel.csv
python src/06_event_study_plots.py --panel data/event_panel.csv --outdir output/figures
python src/07_did_sdid_analysis.py --panel data/event_panel.csv --outdir output
python src/08_batch_event_did_sdid_with_reviews.py --players data/players_daily.csv --reviews data/reviews_daily.csv --announcements data/announcements_labeled.csv --outdir output/batch_event_analysis_with_reviews_importance2 --pre-days 21 --post-days 14 --min-importance 2 --exclude-contaminated-controls
```

## 数据文件格式

### data/games.csv

```csv
appid,game,group,event_id,steamdb_csv,start_date,end_date
413150,Stardew Valley,treated,E1,data/raw/stardew_steamdb_raw.csv,2024-02-27,2024-04-02
105600,Terraria,control,E1,data/raw/terraria_steamdb_raw.csv,2024-02-27,2024-04-02
```

### data/events.csv

```csv
event_id,treated_appid,treated_game,event_date,announce_type,description,pre_days,post_days
E1,413150,Stardew Valley,2024-03-19,content_update,Stardew Valley 1.6 Update Available now,21,14
```

### SteamDB raw CSV

```csv
"DateTime","Players","Average Players"
"2015-12-01 00:00:00",3,2
```

