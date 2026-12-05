# 第 2 部分：主實驗、ensemble、超參數與消融實驗

## 這個資料夾在做什麼
第 1 部分（repo 根目錄的 `scripts/`、`results/`）建好了資料和夥伴的模型（Set A／B／C）。這個資料夾在同一份資料、同一組切分和指標上，回答三個問題：

1. **換別的模型會不會更好？** 試了 LR、線性 SVM、naive Bayes、GBM（強 baseline），以及把它們組合起來的 ensemble。
2. **調超參數有沒有幫助？** 每個模型都用巢狀 CV 調參，LR 的範圍從夥伴的 4 組擴大到 84 組。
3. **拿掉某些特徵，表現會怎麼變？** 也就是消融實驗：Set A／B／C，以及一次拿掉一個文風特徵。

**一句話結論：** ours（夥伴的 Set C）明顯贏過強 baseline GBM（test macro-F1 +2.44）。換模型、擴大調參範圍、加文風特徵都沒有讓分類變好；ensemble 只讓「排序」變好（AUC +1.0）。

## 資料夾結構
```
main_experiments/
├── README.md       ← 你正在看的說明
├── code/           ← 程式：產生下面所有結果（各檔用途見「程式」一節）
├── tables.md       ← 所有表格（英文，可以直接貼進論文）
├── *.tsv           ← 同樣的表格，給程式讀的版本
├── figures/        ← 消融圖
└── predictions/    ← 每則 dev／test 訊息的實際預測結果
```

## 共同設定
- **全部沿用夥伴的設定：** 資料、切分、指標、分類門檻。
  - 48,550 則 Cofacts 訊息，依「家族」切成 train 33,985／dev 4,855／test 9,710 則。
  - CV 用夥伴的同一組 5 折。
  - 分類門檻 = train 的謠言比例（0.7445）。
  - 審核佇列 = 分數最高的 20%（test 為 1,942 則），目標精準度 ≥ 90%。
- **test 只跑了一次（2026-12-05）。** 模型、超參數範圍、主表的列、要做的比較，都在跑 test 之前定案。
- **中間結果** 放在 `results/main_exp/`（被 gitignore），可以用下面的指令重新產生。

## 重新產生
```sh
conda activate dm-final                # 夥伴 requirements.txt 的版本
python scripts/reproduce.py core       # 夥伴的流程：下載資料、產生 results/（需要 HF_TOKEN）
bash main_experiments/code/run_all.sh  # 約 2 小時，大部分時間在 GBM 調參
```
`run_all.sh` 會先自動確認兩件事：夥伴的 LR 在每一折、dev、test 的結果都跟夥伴完全相同（印出 `CHECK_PASSED`、`FINAL_CHECK_PASSED`）。確認通過後，才產生下面的檔案。

## 程式（`code/`，依執行順序）
| 檔案 | 用途 |
|---|---|
| `run_all.sh` | 依序執行下面所有程式，從頭重現全部結果 |
| `common.py` | 共用工具：讀資料、切折、字元特徵。切折、指標、文風特徵都直接用夥伴 `scripts/` 的函式，確保比較公平 |
| `layer1.py` | 第 1 層文字模型（LR、SVM、NB、GBM）的巢狀 CV 調參，輸出每則訊息的「文字分數」 |
| `layer2.py` | 第 2 層與 ensemble：組合文字分數與文風特徵，算出主實驗與消融的所有系統。`--check` 和夥伴的結果比對；`--final` 在 dev／test 上各跑一次 |
| `timing.py` | 量每個模型的訓練與預測時間（成本表） |
| `tables.py` | 產生 `tables.md`、所有 `.tsv` 與消融圖 |
| `predictions.py` | 產生 `predictions/` 裡逐則訊息的預測檔與範例 |

## 輸出檔案
| 檔案 | 內容 |
|---|---|
| [tables.md](tables.md) | 下列所有表格的 Markdown 版（英文、粗體為每欄最佳），可以直接貼進論文草稿 |
| `main_table.tsv` | 主實驗表。12 個系統：3 個 baseline、強 baseline（GBM）、4 個單一文字模型、ours（Set C）、3 個 ensemble。內容是 CV 平均 ± 標準差，以及 test 結果與 95% 信賴區間 |
| `significance.tsv` | 5 組事先定好的比較。CV 用 5 折配對 t 檢定，test 用差異的家族 bootstrap 95% 信賴區間 |
| `confusion.tsv` | test 混淆矩陣、兩類各自的 precision／recall、審核佇列裡有幾則謠言 |
| `ablation_table.tsv` | 消融表：5 個文字模型 × 11 種輸入組合（Set A、Set B k=1–4、Set C、樹模型頭、拿掉某一個文風特徵） |
| `figures/ablation_delta.{pdf,png}` | 消融圖：每種組合和 Set C 的 CV macro-F1 差異，誤差線為 95% 信賴區間 |
| `slices.tsv` | test 切片：跟夥伴相同的 8 個切片（長短、標點、情緒詞、轉傳）× 4 個系統 |
| `cost_table.tsv` | 成本：調參時間、單執行緒訓練秒數、每則訊息的預測毫秒數 |
| `hyperparameters.tsv` | 每個模型在 5 折與最終模型各自選中的超參數 |
| `hyperparameter_grid.tsv` | 完整搜尋紀錄：每個分區、每組設定的內層 3 折分數 |
| `predictions/test_predictions.tsv.gz`、`dev_predictions.tsv.gz` | **實際預測結果**：每則訊息一列，主表每個系統各 3 欄。`_prob` 是謠言機率；`_pred` 是預測類別（1 = 謠言）；`_rank` 是佇列名次（1 = 最可疑，test 名次 ≤ 1,942 就會進入佇列） |
| `predictions/methods.tsv` | 預測檔欄名、系統代號、表上名稱的對照 |
| `predictions/examples.tsv` | ours 最有把握的對與錯，4 種情況各 3 則，附 GBM 與 stacking 的機率，以及訊息開頭 80 字 |

## 系統怎麼組成
- **第 1 層：文字模型。** 讀字元 n-gram，輸出一個「文字分數」。共 4 種：
  - logistic regression（LR）
  - 線性 SVM
  - naive Bayes
  - GBM：先用 SVD 把特徵壓到幾百維，再做 gradient boosting
  - 每種都用巢狀 CV 調參：外層 5 折，內層 3 折。
  - 「夥伴的 LR」完全照夥伴的 4 組設定；「LR（擴大範圍）」試 84 組。
- **第 2 層：** 標準化之後接一個 LR。輸入有三種：
  - Set A：只有文字分數
  - Set B：跟標籤相關最高的 k 個輸入，在每個訓練折裡挑
  - Set C：文字分數加上 4 個文風特徵（長度、!/? 密度、情緒詞密度、轉傳要求）
  - 第 2 層用的文字分數一律是「折外分數」，也就是每則訊息的分數都來自沒看過它的模型。
- **Ensemble：**
  - 機率平均：4 個模型 Set A 機率的平均。
  - stacking：用 4 個文字分數再訓練一個 LR。
  - stacking＋文風：再加上 4 個文風特徵。
  - 成員是 LR（擴大範圍）、SVM、NB、GBM。
- **ours = 夥伴的 Set C。** 團隊在 2026-12-05 決定維持不換。

## 怎麼讀（以 test 為主，括號內是 CV）
1. **ours 明顯贏過強 baseline（GBM）。**
   - macro-F1 是 77.23 vs 74.79，差 +2.44，95% 信賴區間 [+1.67, +3.21]（CV 5 折全贏，p = 0.003）。
   - 差距主要來自謠言的 recall：80.5% vs 76.2%。
   - AUC 只多 +0.41 [−0.03, +0.86]，佇列精準度沒有差別。也就是說，GBM 的排序幾乎一樣好，但用門檻切分類時抓到的謠言比較少。
2. **單一模型：LR 和 SVM 並列最好。**
   - SVM 的 macro-F1 在 CV 上 5 折全贏 LR，但 test 上沒有顯著差異（+0.08）。
   - SVM 的 AUC 在 CV 和 test 都比較低：test −0.17 [−0.27, −0.06]。
   - NB 最差，macro-F1 73.66。
3. **超參數：擴大 LR 的範圍沒有帶來進步。**
   - test 差 +0.05 [−0.08, +0.19]。84 組設定裡仍然選中 C = 8，跟夥伴相同。
   - GBM 擴大範圍後，AUC 從 0.873 升到 0.879（CV）。
4. **Ensemble 讓排序變好，但分類沒有變好。**
   - stacking 比 ours：AUC +0.99 [+0.77, +1.21]，佇列精準度 +0.57 [+0.15, +0.94]。
   - 但 macro-F1 −0.20 [−0.70, +0.28]，不顯著。
   - test macro-F1 最高的是 stacking＋文風（77.29），但仍在 ours 的信賴區間內。
   - CV 上一次拿掉一個成員：拿掉 GBM，AUC 掉最多；拿掉 SVM，macro-F1 掉最多；LR 和 NB 可有可無。
5. **消融：文風特徵對 LR、SVM、GBM 沒有幫助。**
   - Set C 比 Set A：+0.07 [−0.07, +0.21]（CV 差 0.00，p = 0.99）。
   - Set B 在每一折、每個模型都挑「文字分數＋情緒詞」，結果跟 Set A 一樣。
   - 唯一的例外是 NB：文風特徵讓 test macro-F1 +1.71、CV +1.10（5 折全進步），而且**全部來自長度**，拿掉長度就跟 Set A 一模一樣。原因是 NB 把每個字的證據相加，訊息越長分數就越極端，長度剛好可以修正這個偏差。
6. **混淆矩陣：**
   - ours 判為謠言的訊息中，92.6% 真的是謠言；全部謠言中，抓到 80.5%。
   - 真實訊息的 recall 是 81.3%。
   - 審核佇列 1,942 則裡有 1,917 則是謠言。所有文字模型都超過 90% 的目標（97.3%–99.3%）；三個 baseline 都只有約 74%，等於隨便挑。
7. **切片：**
   - 有轉傳要求、有情緒詞的訊息最難分（macro-F1 約 73，其他切片約 76–79）。這兩個切片的謠言比例也比較高（81%、80%）。
   - 每個切片的佇列精準度都 ≥ 98%。
   - GBM 在每個切片的 macro-F1 都最低。
8. **成本（單執行緒）：**

   | 系統 | 訓練 | 每則訊息預測 |
   |---|---|---|
   | ours | 13 秒 | 0.28 ms |
   | GBM | 380 秒 | 0.53 ms |
   | stacking | 409 秒 | 1.18 ms |

   stacking 多花約 30 倍的訓練時間，換到的是 AUC +1.0，macro-F1 沒有進步。
9. **例子（`predictions/examples.tsv`）：**
   - 最有把握的謠言：詐騙招募話術，例如兼職、虛擬貨幣。
   - 誤報：政治話題，例如「蔡英文有博士學歷」，以及像貼圖詐騙的活動訊息。
   - 漏抓：長得像新聞稿、或附 LINE TODAY 連結的謠言，例如住宿補助、「僵屍鹿」的新聞式訊息。模型可能把「新聞格式或連結」當成可信的訊號，這只是從例子看到的推測，還沒驗證。

## 注意事項
- **夥伴的數字被完整重現。** 夥伴三種模型（A、B、C）的每折 CV 指標，以及 dev、test 的機率與指標，都跟夥伴的結果完全相同（最大差異 < 1e-15）。主表的「LR（Set A）」和「ours」就是夥伴的 A 和 C。
- **test 只用了一次，但有一個例外要說明。**
  - 驗證程式時，先跑了「夥伴的 LR」這一組的 final 檢查。夥伴的 A、B、C 的 test 數字本來就已經公開，但這次也同時印出了同一組消融列（例如 C 加樹模型頭、C 拿掉長度）的 test 數字。
  - 這些列的設計早就定好，之後沒有任何選擇參考它們。
- **「Best CV ensemble」是指 stacking。**
  - 這組比較是在 GBM 擴大範圍前、依當時的 CV 結果定的。
  - 擴大範圍後，stacking＋文風的 CV macro-F1 是 77.04，stacking 是 77.02，兩者幾乎相同。比較的對象沒有因此更動。
- **GBM 的最佳設定仍在範圍邊緣，但進步已經在變小。**
  - 選中的是 SVD 500 維、63 個葉子、1000 棵樹（5 折裡選中的 SVD 維數是 4 次 500、1 次 300）。
  - 內層 AUC 每多一格的進步：SVD 300→500 只有 +0.0016，樹 500→1000 只有 +0.0019，葉子 31→63 是 +0.0026。
  - 就算再擴大一格，也很難追上 LR（0.884）。論文的限制段落要寫進去。
- **GBM 的數字跟執行緒數有關。**
  - 浮點數加總順序不同，SVD 和樹會有些微差異。
  - 用 2 個執行緒（`run_all.sh` 的設定）可以完全重現；用 1 個執行緒時，test 分數的排序相關係數是 0.969，AUC 是 88.11 vs 88.37。
  - 其他模型不受影響。
- **SVM 每一折選的設定都不同**（C 在 0.3 和 1 之間、n-gram 1–2 或 1–3）。內層 AUC 在這些設定之間幾乎一樣，所以選哪一個影響不大。
- **成本表的「調參時間」** 是共用 server 上平行跑的實際經過時間，只能看相對大小。訓練與預測時間是單執行緒的實測值。
- **Set B 的 k。** 作業要求說明 k 的選擇。我們報告 k = 1–4 全部的結果（夥伴原本的 B 是 k = 2）。因為每一折都先挑到文字分數，k 怎麼選對結論都沒有影響。

## 資料來源與授權
`predictions/examples.tsv` 的訊息文字取自 Cofacts，只保留開頭 80 字。

本編輯資料取自「Cofacts 真的假的」訊息回報機器人與查證協作社群，採 CC BY-SA 4.0 授權提供。若欲補充資訊請訪問 Cofacts LINE bot https://line.me/ti/p/@cofacts

This data by Cofacts message reporting chatbot and crowd-sourced fact-checking community is licensed under CC BY-SA 4.0. To provide more info, please visit Cofacts LINE bot https://line.me/ti/p/@cofacts
