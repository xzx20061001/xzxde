# 选题 2：函数型 Lee-Carter 模型的中国省级死亡率预测 — 研究框架图

> 渲染方式：GitHub / VS Code（安装 Mermaid 插件）/ Typora / Obsidian 均可直接渲染 Mermaid 图表。

---

## 一、总体研究框架（总览）

```mermaid
flowchart TB
    subgraph DATA["📊 数据层 Data Layer"]
        D1["人口普查 (2000/2010/2020)\n年龄别死亡数 + 暴露人口"]
        D2["1% 抽样调查 (2005/2015)\n补充中间年份"]
        D3["统计年鉴\n省级历年数据"]
        D4["31 个省/自治区/直辖市\n单岁组 0-100+"]
    end

    subgraph PREP["🔧 预处理 Preprocessing"]
        P1["数据清洗\n缺失值插补 / 异常值检测"]
        P2["死亡率计算\nm_x = D_x / E_x"]
        P3["对数变换\nln(m_x) 稳定方差"]
        P4["省级面板构建\n省 × 年份 × 年龄 三维张量"]
    end

    subgraph FDA["🎯 函数化与分解 Functional Decomposition"]
        F1["加权惩罚样条平滑\n权重 = 死亡数倒数方差\n→ 连续曲线 f_t(x)"]
        F2["鲁棒 FPCA\n迭代降权异常年份\n→ μ(x) + Σ β_{t,k} φ_k(x)"]
        F3["主成分选择\n解释方差阈值 / CV\n→ 确定 K"]
    end

    subgraph TS["⏳ 时间序列预测 Time Series Forecasting"]
        T1["得分序列建模\nβ_{1,t} ~ ARIMA(p1,d1,q1)\nβ_{2,t} ~ ARIMA(p2,d2,q2)\n⋮"]
        T2["向前 h 步预测\nβ̂_{T+h,k} + 预测区间"]
        T3["K-L 展开重建\nf̂_{T+h}(x) = μ(x) + Σ β̂_{T+h,k} φ_k(x)"]
        T4["还原为死亡率\nm̂_{x,T+h} = exp(f̂_{T+h}(x))"]
    end

    subgraph EVAL["📐 模型评估 Model Evaluation"]
        E1["滚动窗口样本外预测\n训练集 T₀ 年 → 预测 T-T₀ 年"]
        E2["精度指标\nMAPE / RMSE / MAE (年龄别)"]
        E3["区间评估\nInterval Score / 覆盖率"]
        E4["基准对比\n经典 LC / 平滑 LC / CBD / HU"]
    end

    subgraph MULTI["🔗 多层次联合建模 Multilevel Joint Modeling"]
        M1["多层次 FPCA\nf_{t,p}(x) = μ(x) + η_p(x)\n       + Σ β_{k,t} φ_k(x)\n       + Σ γ_{k,t,p} ψ_{k,p}(x)"]
        M2["共享因子预测\nβ_{k,t} → 全国共同趋势"]
        M3["省份特异性预测\nγ_{k,t,p} → 省级偏差"]
        M4["相干预测\nCoherent Forecasting\n小省借力大省信息"]
    end

    subgraph OUTPUT["📋 产出 Output"]
        O1["省级死亡率预测值\n(2025-2050)"]
        O2["预测区间\n(80% / 95%)"]
        O3["预期寿命估计\ne₀ 省级时序"]
        O4["方法比较报告\n精度排序"]
    end

    DATA --> PREP
    PREP --> FDA
    FDA --> TS
    TS --> EVAL
    FDA --> MULTI
    MULTI --> TS
    TS --> OUTPUT
    EVAL --> OUTPUT

    style DATA fill:#e1f5fe,stroke:#01579b
    style PREP fill:#fff3e0,stroke:#e65100
    style FDA fill:#e8f5e9,stroke:#1b5e20
    style TS fill:#fce4ec,stroke:#880e4f
    style EVAL fill:#f3e5f5,stroke:#4a148c
    style MULTI fill:#e0f2f1,stroke:#004d40
    style OUTPUT fill:#fff8e1,stroke:#f57f17
```

---

## 二、HU 框架核心算法流程（方法细节）

```mermaid
flowchart LR
    subgraph INPUT["输入"]
        A["ln m_{x,t}\n年龄 × 年份矩阵"]
    end

    subgraph STEP1["步骤1: 平滑"]
        B["加权惩罚回归样条\nf_t(x) = smooth(ln m_{x,t})\n权重 ∝ 死亡数"]
    end

    subgraph STEP2["步骤2: FPCA"]
        C["均值函数 μ(x)\n+ 协方差算子谱分解\n→ 特征函数 φ_k(x)\n→ 得分 β_{t,k}"]
    end

    subgraph STEP3["步骤3: 鲁棒化"]
        D["计算 ISE_t (积分平方误差)\n降权 ISE 过大的年份\n迭代至权重收敛"]
    end

    subgraph STEP4["步骤4: 选 K"]
        E["解释方差 ≥ 95%\n或 CV / AIC\n通常 K = 2~6"]
    end

    subgraph STEP5["步骤5: 预测"]
        F["各 β_{k,t} ARIMA 建模\n→ β̂_{T+h,k}\n→ f̂_{T+h}(x) K-L 重建\n→ exp 还原 m̂"]
    end

    subgraph STEP6["步骤6: 区间"]
        G["Bootstrap 模拟\n得分不确定性\n+ 截断误差\n→ 预测区间"]
    end

    INPUT --> STEP1 --> STEP2 --> STEP3 --> STEP4 --> STEP5 --> STEP6
```

---

## 三、HU vs. 经典 Lee-Carter：方法对比

```mermaid
flowchart TB
    subgraph LC["经典 Lee-Carter (1992)"]
        LC1["ln m_{x,t} = a_x + b_x k_t + ε_{x,t}"]
        LC2["a_x = 均值 (离散向量)\nb_x = 敏感度 (1个离散向量)\nk_t = 时期指数 (1个时间序列)"]
        LC3["局限:\n• 离散年龄，未利用平滑性\n• 单因素，无法捕捉旋转\n• 对异常年份敏感\n• 各年龄等权"]
    end

    subgraph HU["函数型 HU 框架 (2007)"]
        HU1["ln m_{x,t} = μ(x) + Σ β_{t,k} φ_k(x) + e_t(x)"]
        HU2["μ(x) = 平滑均值函数\nφ_k(x) = 多主成分平滑函数 (K≥2)\nβ_{t,k} = 多个得分时间序列"]
        HU3["改进:\n✅ 惩罚样条平滑\n✅ 多因素，捕捉旋转\n✅ 鲁棒 FPCA 降权异常值\n✅ 加权平滑 (权重∝死亡数)\n✅ Bootstrap 预测区间"]
    end

    LC --> HU

    style LC fill:#ffebee,stroke:#c62828
    style HU fill:#e8f5e9,stroke:#2e7d32
```

---

## 四、多层次联合建模：省级信息借用示意

```mermaid
flowchart TB
    subgraph NATIONAL["🇨🇳 全国层面"]
        N1["μ(x)\n全国均值函数"]
        N2["φ_k(x)\n全国共享主成分"]
        N3["β_{k,t}\n全国共同得分序列"]
    end

    subgraph PROVINCES["🏙️ 省级层面 (31省)"]
        direction LR
        P1["η_1(x)\n北京偏差"]
        P2["η_2(x)\n上海偏差"]
        P3["η_3(x)\n广东偏差"]
        PDOT["⋯"]
        P31["η_31(x)\n西藏偏差"]
    end

    subgraph PROV_TS["📈 省级特异性时间演化"]
        PT1["γ_{k,t,1}\n北京特异性得分"]
        PT2["γ_{k,t,2}\n上海特异性得分"]
        PTDOT["⋯"]
        PT31["γ_{k,t,31}\n西藏特异性得分"]
    end

    subgraph FORECAST["🔮 相干预测"]
        F1["共享因子主导长期趋势\nβ_{k,T+h} → 全国方向"]
        F2["省份特异性收敛\nγ_{k,T+h,p} → 0 (长期)"]
        F3["小省借用大省信息\n改善预测精度"]
    end

    NATIONAL --> PROVINCES
    NATIONAL --> PROV_TS
    PROVINCES --> FORECAST
    PROV_TS --> FORECAST

    style NATIONAL fill:#e3f2fd,stroke:#1565c0
    style PROVINCES fill:#fff3e0,stroke:#ef6c00
    style PROV_TS fill:#fce4ec,stroke:#c62828
    style FORECAST fill:#e8f5e9,stroke:#2e7d32
```

---

## 五、模型评估：滚动窗口交叉验证

```mermaid
flowchart LR
    subgraph ROLL["滚动窗口设计"]
        direction TB
        R1["窗口1: 2000-2010 训练 → 预测 2011-2020"]
        R2["窗口2: 2001-2011 训练 → 预测 2012-2020"]
        R3["窗口3: 2002-2012 训练 → 预测 2013-2020"]
        RDOT["⋯"]
        RN["窗口N: 2005-2015 训练 → 预测 2016-2020"]
    end

    subgraph METRICS["评估指标"]
        M1["MAPE\n平均绝对百分比误差"]
        M2["RMSE\n均方根误差"]
        M3["Interval Score\n区间得分 (兼顾宽度+覆盖率)"]
        M4["Coverage Rate\n95%预测区间实际覆盖率"]
    end

    subgraph COMPARE["对比模型"]
        C1["① 经典 LC (Lee-Carter 1992)"]
        C2["② 平滑 LC (LC + 事后平滑 b_x)"]
        C3["③ HU 全国模型 (fdm)"]
        C4["④ HU 省级独立模型"]
        C5["⑤ HU 多层次联合模型"]
        C6["⑥ CBD 模型 (高龄对照)"]
    end

    ROLL --> METRICS
    METRICS --> COMPARE

    style ROLL fill:#e1f5fe,stroke:#01579b
    style METRICS fill:#fff3e0,stroke:#e65100
    style COMPARE fill:#f3e5f5,stroke:#6a1b9a
```

---

## 六、技术栈与 R 包对应关系

```mermaid
flowchart TB
    subgraph DE["数据工程"]
        DE1["tidyverse / data.table\n数据清洗与整合"]
        DE2["sf / sp\n省级地理信息"]
    end

    subgraph FDA["函数型数据分析"]
        FDA1["demography::fdm()\nHU 框架核心拟合"]
        FDA2["demography::forecast.fdm()\n死亡率预测"]
        FDA3["refund::fpca.face()\n快速 FPCA（稀疏数据）"]
        FDA4["fdapace::FPCA()\nPACE 方法 FPCA"]
    end

    subgraph TS["时间序列"]
        TS1["forecast::auto.arima()\n自动 ARIMA 建模"]
        TS2["forecast::forecast()\n得分序列预测"]
        TS3["ftsa::ftsm()\n函数型时间序列"]
    end

    subgraph VIZ["可视化"]
        VIZ1["rainbow::fds()\n函数型数据对象"]
        VIZ2["ggplot2 + viridis\n省级死亡率热力图"]
        VIZ3["demography::plot.fdm()\n模型诊断图"]
    end

    subgraph BENCH["基准对比"]
        BENCH1["demography::lca()\n经典 Lee-Carter"]
        BENCH2["StMoMo::fit()\nCBD 等随机死亡率模型"]
    end

    DE --> FDA
    FDA --> TS
    TS --> VIZ
    FDA --> BENCH
    BENCH --> VIZ

    style DE fill:#eceff1,stroke:#37474f
    style FDA fill:#e8f5e9,stroke:#2e7d32
    style TS fill:#e3f2fd,stroke:#1565c0
    style VIZ fill:#fce4ec,stroke:#c62828
    style BENCH fill:#fff3e0,stroke:#ef6c00
```

---

## 七、18 个月研究路线图（甘特图）

```mermaid
gantt
    title 选题2: 函数型 Lee-Carter 省级死亡率预测 — 研究时间线
    dateFormat  YYYY-MM
    axisFormat  %Y-%m

    section 阶段1: 基础准备
    文献精读与综述撰写       :a1, 2025-07, 3M
    数据申请与收集           :a2, 2025-08, 2M
    省级死亡率数据库整理     :a3, 2025-10, 2M

    section 阶段2: 方法实现
    HU框架R代码复现         :b1, 2025-11, 1M
    全国数据拟合与诊断       :b2, 2025-12, 1M
    省级独立模型拟合         :b3, 2026-01, 2M

    section 阶段3: 核心建模
    多层次联合建模           :c1, 2026-02, 2M
    时间序列预测与区间构建   :c2, 2026-04, 2M

    section 阶段4: 评估与对比
    滚动窗口交叉验证         :d1, 2026-06, 2M
    6种模型系统比较          :d2, 2026-07, 1M

    section 阶段5: 写作与发表
    敏感性分析与稳健性检验   :e1, 2026-08, 1M
    论文撰写                 :e2, 2026-09, 2M
    投稿与修订               :e3, 2026-11, 3M
```

---

## 八、预期产出

| 产出类型 | 内容 | 目标期刊/平台 |
|---|---|---|
| **方法论论文** | HU 框架的中国省级扩展与多层次建模 | *Demographic Research* / *Population Studies* |
| **应用论文** | 中国省级死亡率预测 (2025-2050) 与养老保险含义 | 《人口研究》/《中国人口科学》 |
| **数据产品** | 中国省级单岁组死亡率面板数据 (2000-2020) | 中国人口数据平台 / GitHub |
| **R 包** | `cnmort` — 中国省级死亡率预测 R 包 | CRAN / GitHub |
| **政策报告** | 省级预期寿命预测与养老金精算含义 | 相关部门 |

---

## 附录：核心公式速查

### HU 模型

$$\ln m_{x,t} = \underbrace{\mu(x)}_{\text{平滑均值函数}} + \underbrace{\sum_{k=1}^{K} \beta_{t,k} \phi_k(x)}_{\text{函数型主成分分解}} + \underbrace{e_t(x)}_{\text{函数型残差}}$$

### 多层次扩展

$$f_{t,p}(x) = \mu(x) + \eta_p(x) + \sum_{k=1}^{K} \beta_{t,k} \phi_k(x) + \sum_{j=1}^{J} \gamma_{t,j,p} \psi_{j,p}(x) + \epsilon_{t,p}(x)$$

### 预测重建

$$\hat{m}_{x,T+h} = \exp\left(\hat{\mu}(x) + \sum_{k=1}^{K} \hat{\beta}_{T+h,k} \hat{\phi}_k(x)\right)$$

### 预测区间 (Bootstrap)

$$\hat{f}_{T+h}^{(b)}(x) = \hat{\mu}(x) + \sum_{k=1}^{K} \hat{\beta}_{T+h,k}^{(b)} \hat{\phi}_k(x) + e^{(b)}(x)$$

模拟 $B=1000$ 次后取 $\alpha/2$ 和 $1-\alpha/2$ 分位数。
