---
layout: post
title: "C++ 交易系统（W1）：多证券账户模型、风控冻结与订单状态机推演"
date: 2026-12-24 16:00:00 +0800
series: trading-system
permalink: /trading-system/week01/
tags: [C++, 交易系统, OMS, A股, 账本模型]
description: "从最底层的值类型出发，循序渐进搭起证券目录、账户持仓、委托订单、事前风控与订单管理器之间的协作关系，并推演撤单途中成交的 11 条经典事件。"
toc: true
math: true
---

[C++ 交易系统 12 周记录 · 系列首页]({{ '/trading-system/' | relative_url }})

## 本篇要回答什么

如果一个普通 A 股现金账户同时持有两只股票——`600000.SH`（500 股昨仓）与 `000001.SZ`（200 股昨仓），账户可用现金 100,000 分，并允许同时挂出多张买卖限价单——在接触网络协议、行情订阅或交易所网关之前，系统内核必须先把下面三个问题立住：

1. **对象怎么分家、彼此怎样协作？** 证券元数据、账户资金、单股持仓、委托请求、订单状态、事件流、事前风控和订单管理器之间，谁拥有什么数据、谁只能读、谁有权改？
2. **一笔委托进来，按证券查还是按账户查？** 为什么卖出按证券冻结，买入却按整个账户冻结？
3. **异常回报交错到达时，账本如何不出错？** 如果一笔卖单在撤单途中又成交了，同一笔成交回报还重复送达，紧接着另一笔买单先收到成交、后收到迟到的受理确认，每一步的订单状态和账户账本应该怎样变化？

下面从最底层的计量单位出发，沿着**依赖从底层到上层**的顺序，一层一层把最小可运行交易内核的建模思路、关键 C++20 定义、模块协作关系与状态机推演讲清楚。

<!--more-->

## 1. 首版业务边界与模块全景

先把问题范围收紧在一个最小闭环内：

- **标的与账户**：单个普通现金账户、多只沪深主板普通 A 股、多张并行挂单；
- **委托与记账**：连续竞价、当日有效限价单、忽略税费、成交金额即时记入现金；
- **暂不覆盖**：集合竞价、新股特殊期、停复牌、公司行为、融资融券及其他板块（遇到不支持的情形，拒绝新单并写明原因）。

在这个边界内，整个交易核心由六个层次清晰、单向依赖的模块组成：

```text
                    ┌──────────────────────────────┐
                    │       基础值类型 (types)       │
                    │ InstrumentId / Quantity / Money │
                    └──────────────┬───────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         ▼                         ▼                         ▼
┌─────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│  证券目录 (只读)  │      │ 账户与持仓 (账本)  │      │ 委托 / 订单 / 事件 │
│ InstrumentCatalog│     │ Account / Position│      │ OrderRequest     │
│ symbol ↔ id     │      │ cash + positions │      │ Order / Status   │
└────────┬────────┘      └────────┬─────────┘      │ Event / Kind     │
         │                        │                └────────┬─────────┘
         └──────────────┬─────────┴─────────────────────────┘
                        ▼
             ┌────────────────────┐
             │  事前风控 (纯函数)   │
             │   check_order()    │  只读校验，不改账
             └──────────┬─────────┘
                        ▼
             ┌────────────────────┐
             │  订单管理器 (唯一写) │
             │    OrderManager    │  独占账本、订单表与成交去重集
             │  submit() / apply()│
             └────────────────────┘
```

先记住三条贯穿整套设计的架构原则：

- **职责分离**：`OrderRequest` 描述“想下什么单”，`Order` 跟踪“这单走到哪了”，`Event` 表示“外部发生了什么事实”，`check_order()` 只判断“能不能放行”。
- **单一写入者（Single Writer）**：只有 `OrderManager` 有权修改订单表和账户账本，其余所有模块只能拿 `const` 视图查询。
- **回放与发单分离**：核心状态机只负责消费归一化事件并推进内存状态，不夹带任何网络发送逻辑，这样同一组事件流可以在本地确定性重演。

接下来按依赖关系从底层往上，逐一展开每个模块的定义与它们之间的衔接。

## 2. 第一层：基础值类型与只读证券目录

### 2.1 用整数计量价格与股数，给证券分配显式内部编号

交易账本最忌讳用 `double` 存金额——二进制浮点在累加成交额和计算价差退款时会引入舍入误差。因此所有底层计量全部落到强语义整数别名上：

```cpp
namespace trading {
    using InstrumentId = std::uint32_t;  // 0 保留，ID 由证券表显式分配
    using OrderId = std::string;         // 单账户内唯一的本地订单号
    using TradeId = std::string;         // 成交编号（本阶段单订单内唯一）
    using Quantity = std::int64_t;       // 股
    using Money = std::int64_t;          // 分（普通 A 股练习）

    enum class Side { Buy, Sell };
    enum class Exchange { SSE, SZSE };
}
```

这里顺手定下了两个标识约定：

- `InstrumentId` 用无符号 32 位整数，且显式保留 `0` 作为无效哨兵值。内部模块（持仓表、订单、风控、后续的行情与策略）统一按 `InstrumentId` 索引，避免热路径反复做字符串哈希和拷贝；
- 整数 ID 由证券目录显式指定，不依赖输入文件行号或容器遍历顺序，确保跨运行可复现。

### 2.2 `Instrument` 与 `InstrumentCatalog`：把非法证券拦在入口外

外部文本输入里出现的是带交易所后缀的代码（例如 `600000.SH`），内部流转的是 `InstrumentId`。负责把这两端桥接起来的，是程序启动时构造、之后全程只读的证券目录：

```cpp
struct Instrument {
    InstrumentId id;     // 内部唯一非零编号，订单和持仓用它标识证券
    std::string symbol;  // 6 位数字 + 交易所后缀，如 600000.SH
    Exchange exchange;   // SSE 对应 .SH，SZSE 对应 .SZ
    Money tick_fen;      // 最小价格变动单位（分），限价须是其整数倍
    Quantity buy_lot;    // 买入申报单位（股），A 股主板通常为 100
};

class InstrumentCatalog {
public:
    explicit InstrumentCatalog(std::initializer_list<Instrument> instruments) {
        for (const auto& i : instruments) {
            // 1. 证券代码必须满 9 位、前 6 位纯数字、后缀与交易所一致
            const bool valid_symbol = i.symbol.size() == 9 &&
                i.symbol.find_first_not_of("0123456789") == 6 &&
                ((i.exchange == Exchange::SSE && i.symbol.ends_with(".SH")) ||
                 (i.exchange == Exchange::SZSE && i.symbol.ends_with(".SZ")));

            // 2. ID 不可为保留值 0，价位和买入单位必须为正
            if (i.id == 0 || !valid_symbol || i.tick_fen <= 0 || i.buy_lot <= 0)
                throw std::invalid_argument("证券定义错误：" + i.symbol);

            // 3. 双向唯一：emplace().second 为 false 表示键已存在且未覆盖
            if (!by_id_.emplace(i.id, i).second || !by_symbol_.emplace(i.symbol, i.id).second)
                throw std::invalid_argument("证券 ID 或代码重复：" + i.symbol);
        }
    }

    const Instrument& at(InstrumentId id) const {
        auto it = by_id_.find(id);
        if (it == by_id_.end()) throw std::invalid_argument("未登记证券 ID：" + std::to_string(id));
        return it->second;
    }

    InstrumentId resolve(const std::string& symbol) const {
        auto it = by_symbol_.find(symbol);
        if (it == by_symbol_.end()) throw std::invalid_argument("未登记证券：" + symbol);
        return it->second;
    }

private:
    std::unordered_map<InstrumentId, Instrument> by_id_;
    std::unordered_map<std::string, InstrumentId> by_symbol_;
};
```

构造期守住了三道防线：

1. **格式与交易所一致**：`find_first_not_of("0123456789") == 6`（0-based 下标）精准要求前 6 位全是数字、第 7 位是非数字（`.`），再配合总长 9 和后缀检查，把 `"600000.SZ"` 这类错配直接拒掉；
2. **业务参数有效**：`id != 0`、`tick_fen > 0`、`buy_lot > 0`；
3. **双向唯一防覆盖**：利用 `emplace().second` 和 `||` 短路，不论是两个不同代码抢了同一个 `id`，还是同一个代码注册了两次，都会立即抛异常终止构造，绝不静默覆盖。

这样一来，系统就能把两种完全不同的情况严格分开：**证券未在目录登记**属于输入/配置错误（抛异常终止），而**证券已登记但账户里暂无持仓**属于正常空仓状态（不能卖，但可以提交买单）。

## 3. 第二层：账户与持仓（共享资金，隔离股票）

有了 `InstrumentId` 之后，账本怎么组织就非常自然了：一个账户下，**现金是全账户共享的一份，持仓则按 `InstrumentId` 各自隔离**。

```text
证券目录 InstrumentCatalog           账户 Account
600000.SH → 101 ────────────────→ positions[101]   昨仓 500 股
000001.SZ → 202 ────────────────→ positions[202]   昨仓 200 股
                                    cash           100000 分
                                    frozen_cash         0 分
```

### 3.1 `Position`：单只证券的日内持仓与 T+1 约束

普通 A 股实行 T+1 交收：今天买入成交的股票计入总持仓，但当天不能卖出。同时，只要卖单挂出去了、还没有最终撤销，这部分股份就已经被占用，不能再被第二张卖单重复卖出。因此单证券持仓需要四个独立字段来表达完整语义：

```cpp
struct Position {
    Quantity yesterday = 0;    // 上一交易日结转的日初持仓，盘中保持不变
    Quantity today_buy = 0;    // 今日累计买入成交量，计入总持仓，当日不可卖
    Quantity today_sell = 0;   // 今日累计卖出成交量，只统计已成交部分
    Quantity frozen_sell = 0;  // 未成交卖单占用的冻结股数之和（含撤单待确认期间）

    // 当前总持仓：冻结的股份尚未卖出，仍计入持仓
    Quantity total() const noexcept { return (yesterday - today_sell) + today_buy; }

    // 当前还可新挂卖单的股数：今日买入不增加可卖量
    Quantity sellable() const noexcept { return yesterday - today_sell - frozen_sell; }

    bool operator==(const Position&) const = default;
};
```

用公式再核对一次两者的区别：

$$
\text{total} = (\text{yesterday} - \text{today\_sell}) + \text{today\_buy},
$$

$$
\text{sellable} = \text{yesterday} - \text{today\_sell} - \text{frozen\_sell}.
$$

拿一组数字检验：如果某只股票日初有 500 股，今天买入 100 股、卖出成交 200 股，另有 50 股挂单待成交，即 `Position{500, 100, 200, 50}`，那么：

- 总持仓 `total() = (500 - 200) + 100 = 400` 股（冻结的 50 股还没卖掉，所以还在总持仓里）；
- 今日可卖 `sellable() = 500 - 200 - 50 = 250` 股（今买的 100 股不能卖，冻结的 50 股也已被占走）。

### 3.2 `Account`：全账户现金与“只读不插空”的持仓查询

```cpp
struct Account {
    Money cash = 0;         // 账户总现金（含已冻结资金）
    Money frozen_cash = 0;  // 未结买单按限价冻结的资金之和
    std::unordered_map<InstrumentId, Position> positions;

    Money available_cash() const noexcept { return cash - frozen_cash; }

    // 查询空仓返回零值副本，避免像 operator[] 那样向持仓表插入空条目
    Position position(InstrumentId id) const {
        const auto it = positions.find(id);
        return it == positions.end() ? Position{} : it->second;
    }

    bool operator==(const Account&) const = default;
};
```

这里有一个 C++ 容器层面的细节很值得注意：`Account` 专门提供了只读的 `position(id)` 成员函数，内部用 `find()` 查找，找不到时返回一个全零的 `Position{}` 副本。原因有两个：

1. `std::unordered_map::operator[]` 是非 `const` 的，无法在只读风控或打印日志时调用；
2. `operator[]` 在键不存在时会**隐式插入一条零值记录**。如果风控检查一只空仓股票能不能卖时误用了 `operator[]`，或者提交了一张尚未成交的新股买单就提前建仓，都会污染 `positions` 表。正确分工是：**只读查询走 `account.position(id)`；卖出冻结改已有仓位走 `account_.positions.at(id)`；只有首次买入真正成交时，才按需在 `positions` 中建仓。**

## 4. 第三层：委托、订单与事件（把静态契约、状态与事实分开）

账本表达的是“现在手里有什么”，接下来需要三组对象来表达“打算做什么”“目前走到哪一步”以及“外部送来了什么消息”。

### 4.1 `OrderRequest`、`Order` 与 7 种状态

```cpp
enum class Status {
    Pending,        // 通过本地检查并登记，等待受理回报
    Accepted,       // 已确认受理，尚未成交
    Partial,        // 部分成交，剩余量仍可成交
    CancelPending,  // 已请求撤单，等待确认；期间仍可能成交，未成交部分继续冻结
    Canceled,       // 撤单已确认，未成交部分已撤销并解冻，此前成交仍有效
    Filled,         // 全部成交，累计成交量等于原始委托量
    Rejected        // 本地检查未通过，未进入订单表，不留冻结
};

// 不可变的原始委托内容：策略、风控、订单管理器与网关共享的契约
struct OrderRequest {
    OrderId order_id;            // 账户内唯一的本地订单号
    InstrumentId instrument_id;  // 标的内部编号
    Side side;                   // Buy 或 Sell
    Quantity qty;                // 原始委托数量（股），部分成交后仍保留原值
    Money limit_fen;             // 每股限价（分）
};

// 可变订单记录：保留原始委托 + 累计成交量 + 当前状态
struct Order {
    OrderRequest request;
    Quantity filled = 0;
    Status status = Status::Pending;

    // 原委托中未成交的股数，注意包含已撤销的部分！
    Quantity remaining() const noexcept { return request.qty - filled; }
};
```

把 `OrderRequest` 和 `Order` 拆开，好处是下游模块（例如事前风控 `check_order`、未来的策略层与网关适配层）只需要消费干净的 `OrderRequest`，而不必关心订单的中间状态。

同时要格外留意 `Order::remaining()` 的语义边界：**它算的是“原始委托量减去累计成交量”，包含已经撤销掉的部分。** 举个例子：委托卖出 300 股，成交 100 股后剩余 200 股撤单成功，此时 `filled = 100`，`remaining()` 仍然返回 `200`。所以后续写状态机时，**绝对不能只看 `remaining() > 0` 就以为订单还能成交或还有冻结可解**，必须结合 `status` 一起判断。

### 4.2 `Event`：驱动整个状态机的归一化事件流

不管是本地回放合成数据，还是以后接入外部模拟柜台回调，外部信息进入核心层之前都会先归一化为统一的 `Event`：

```cpp
enum class Kind {
    Submit,           // 提交新委托
    Ack,              // 柜台确认受理
    Fill,             // 成交回报（qty 为本次新增成交量，price_fen 为成交价，带 trade_id）
    CancelRequest,    // 本地发出撤单申请
    CancelConfirmed,  // 撤单成功回报（qty 为本次确认撤掉的余量）
    CancelRejected    // 撤单被拒（原单仍有效）
};

struct Event {
    int seq;                     // 严格递增的输入次序
    Kind kind;
    OrderId order_id;            // 关联原委托的本地订单号
    InstrumentId instrument_id;  // 归一化后的内部证券编号
    Side side;
    Quantity qty = 0;
    Money price_fen = 0;
    TradeId trade_id{};          // 仅 Fill 必填
};
```

输入解析层在构造 `Event` 时会先守住数据格式底线：按事件类型校验哪些字段必填、哪些必须留空，用 `std::from_chars` 严格解析正整数（避免 `stoi`/`stoll` 依赖 locale 或静默吞掉尾部非数字字符），检查 `seq` 严格递增，并在乘法前检查 `price_fen > max / qty` 防止 64 位有符号整数溢出。

## 5. 第四层：事前风控与订单管理器（把所有模块串成一条链）

前面三层定义了全部静态数据结构，现在看它们怎样在**下单路径**里真正联动起来。

### 5.1 纯函数事前风控：`check_order()`

事前风控被设计成一个**无状态纯函数**：输入只读的 `Account`、`Instrument` 和 `OrderRequest`，输出一个 `RejectReason` 枚举，不修改任何外部状态：

```cpp
enum class RejectReason { None, InvalidOrder, InsufficientCash, InsufficientPosition };

inline RejectReason check_order(const Account& account, const Instrument& instrument,
                                const OrderRequest& request) {
    if (instrument.tick_fen <= 0 || instrument.buy_lot <= 0 ||
        request.instrument_id != instrument.id || request.order_id.empty() ||
        request.qty <= 0 || request.limit_fen <= 0 ||
        request.limit_fen > std::numeric_limits<Money>::max() / request.qty ||
        request.limit_fen % instrument.tick_fen != 0)
        return RejectReason::InvalidOrder;

    if (request.side == Side::Buy) {
        if (request.qty % instrument.buy_lot != 0) return RejectReason::InvalidOrder;
        if (account.available_cash() < request.qty * request.limit_fen)
            return RejectReason::InsufficientCash;
    } else if (request.side == Side::Sell) {
        if (account.position(request.instrument_id).sellable() < request.qty)
            return RejectReason::InsufficientPosition;
    } else {
        return RejectReason::InvalidOrder;
    }
    return RejectReason::None;
}
```

这里有两个值得记牢的工程细节：

- **防乘法溢出必须用除法提前判断**：写成 `limit_fen > max / qty`，绝不能先算 `qty * limit_fen` 再判断是否小于 0——在 C++ 里，有符号整数溢出属于未定义行为（UB），编译器完全有权把溢出的事后检查优化掉；
- **买按手、卖不禁零股**：买单校验 `qty % buy_lot == 0`（主板每手 100 股），卖单则只校验 `sellable() >= qty`，不强求 100 股整数倍，为以后可能出现的零股卖出留出一致的语义。

### 5.2 `OrderManager`：单一写入者如何装配各模块

`OrderManager` 聚合了 `InstrumentCatalog`、`Account`、订单表 `orders_` 和成交去重表 `seen_trades_`，对外只暴露 `submit()`、`apply()` 两个写入口，以及 `account()`、`order(id)` 两个只读视图：

```cpp
class OrderManager {
public:
    OrderManager(InstrumentCatalog catalog, Account opening);
    Status submit(const OrderRequest& request);
    Status apply(const Event& event);
    const Account& account() const noexcept { return account_; }
    const Order& order(const OrderId& id) const { return orders_.at(id); }

private:
    InstrumentCatalog catalog_;
    Account account_;
    std::unordered_map<OrderId, Order> orders_;
    // 按单去重：网络重传或断线重连会重复推送同一笔成交，避免重复记账；
    // 不同订单允许出现相同的成交编号。
    std::unordered_map<OrderId, std::unordered_set<TradeId>> seen_trades_;
};
```

先看构造期校验和已落地的下单/事件路由骨架：

```cpp
OrderManager::OrderManager(InstrumentCatalog catalog, Account opening)
    : catalog_(std::move(catalog)), account_(std::move(opening)) {
    // 当前阶段从无挂单的日初状态启动；带未决订单的重启恢复留到后续对账阶段
    if (account_.cash < 0 || account_.frozen_cash != 0)
        throw std::invalid_argument("期初资金异常或存在未核对冻结");
    for (const auto& [id, pos] : account_.positions) {
        catalog_.at(id);
        if (pos.yesterday < 0 || pos.today_buy != 0 || pos.today_sell != 0 || pos.frozen_sell != 0)
            throw std::invalid_argument("需要无挂单的日初持仓");
    }
}

Status OrderManager::submit(const OrderRequest& request) {
    const auto& instrument = catalog_.at(request.instrument_id);
    if (orders_.contains(request.order_id))
        throw std::invalid_argument("本地订单号重复：" + request.order_id);
    if (check_order(account_, instrument, request) != RejectReason::None)
        return Status::Rejected;

    // 只有通过检查的委托才进入订单表并冻结对应资源
    orders_.emplace(request.order_id, Order{request});
    if (request.side == Side::Buy) {
        account_.frozen_cash += request.qty * request.limit_fen;
    } else {
        account_.positions.at(request.instrument_id).frozen_sell += request.qty;
    }
    return Status::Pending;
}

Status OrderManager::apply(const Event& event) {
    if (event.kind == Kind::Submit)
        return submit({event.order_id, event.instrument_id, event.side, event.qty, event.price_fen});

    // 非 Submit 回报：先定位原单，再核对证券和方向是否一致，矛盾时立刻停下绝不改错账
    auto it = orders_.find(event.order_id);
    if (it == orders_.end()) throw std::invalid_argument("未知订单：" + event.order_id);
    Order& order = it->second;
    const auto& request = order.request;
    if (event.instrument_id != request.instrument_id || event.side != request.side)
        throw std::invalid_argument("回报与原单的证券或方向不一致：" + event.order_id);

    // 接下来根据 event.kind 分派处理 Ack / Fill / CancelRequest / CancelConfirmed / CancelRejected
    ...
}
```

把这条调用链走通之后，开篇的第一个核心问题就水落石出了——**哪些检查与冻结依赖证券 ID，哪些依赖整个账户？**

| 步骤 | 依赖范围 | 具体规则与设计原因 |
|---|---|---|
| 证券存在性、最小价位与买入单位 | 证券级（`InstrumentId` → `Instrument`） | `tick_fen`、`buy_lot` 属于标的静态属性，不同证券规则可能不同 |
| 卖出可卖量校验与卖出冻结 | 证券级（`account.position(id)`） | 股票之间不可替代：卖 `600000.SH` 只能冻结 `101` 的股数，不能挪用 `000001.SZ` |
| 买入可用资金校验与买入冻结 | 账户级（整个 `Account`） | 账户下所有标的共享同一池资金；下单按**限价**预冻结，防并发挂单透支 |
| 本地订单号查重 | 账户级（`orders_`） | 本地订单号在账户内全局唯一，重复属于程序/上游错误直接抛异常，不按普通业务拒单处理 |
| 拒单副作用控制 | 两者均不修改 | `check_order` 未通过时直接返回 `Rejected`，不写入 `orders_`，不留下任何资金或持仓冻结 |

## 6. 已落地路径演示：6 张双证券交错委托的隔离与共享

上面这条 `Submit` 路径已经实现并跑通。用一组包含两只股票的 6 张委托，把“持仓按证券隔离、资金全账户共享”的下单与冻结行为实际走一遍。

**期初状态**：账户现金 `100,000` 分（冻结 `0`，可用 `100,000`）；`600000.SH`（ID `101`）昨仓 `500` 股；`000001.SZ`（ID `202`）昨仓 `200` 股。

| 序号 | 委托 | 结果 | 101 总仓 / 可卖 / 冻结 | 202 总仓 / 可卖 / 冻结 | 账户可用现金（分） | 原因 |
|---:|---|---|---:|---:|---:|---|
| 1 | `SA` 卖 `600000.SH` 300 股 @1000 | `Pending` | 500 / **200** / 300 | 200 / 200 / 0 | 100000 | 冻结 101 的 300 股，202 不受影响 |
| 2 | `SB` 卖 `000001.SZ` 200 股 @1200 | `Pending` | 500 / 200 / 300 | 200 / **0** / 200 | 100000 | 冻结 202 全部 200 股，101 不受影响 |
| 3 | `SC` 卖 `000001.SZ` 100 股 @1200 | `Rejected` | 500 / 200 / 300 | 200 / 0 / 200 | 100000 | 202 可卖为 0，不能挪用 101 剩余的 200 股 |
| 4 | `BA` 买 `600000.SH` 100 股 @800 | `Pending` | 500 / 200 / 300 | 200 / 0 / 200 | **20000** | 冻结 80,000 分共享现金，未成交不增持仓 |
| 5 | `BB` 买 `000001.SZ` 100 股 @500 | `Rejected` | 500 / 200 / 300 | 200 / 0 / 200 | 20000 | 需 50,000 分 > 共享可用现金 20,000 分，拒单不留冻结 |
| 6 | `BC` 买 `000001.SZ` 100 股 @200 | `Pending` | 500 / 200 / 300 | 200 / 0 / 200 | **0** | 需 20,000 分恰好用完剩余可用现金，累计冻结 100,000 分 |

回头看这张表，最关键的验证点有两个：

1. **第 3 张 `SC` 被拒，证明持仓冻结严格按 `InstrumentId` 隔离**——如果把第 2 张 `SB` 从 200 股改成 100 股，`SC` 就会从 `Rejected` 变成 `Pending`（`202` 可卖依次 200 → 100 → 0），而 `101` 的可卖量始终停在 200；
2. **第 5 张 `BB` 被拒且第 6 张 `BC` 通过，同时证明了“资金跨证券共享”和“拒单零残留”**——只要 `BB` 误冻了一分钱，`BC` 就不可能通过；同时 `BA` 和 `BC` 挂出后两只股票的总持仓仍为 500 和 200，因为未成交买单不增加持仓。

## 7. 写状态机前的纸笔推演：11 条事件——撤单途中又成交了

目前代码只落地了 `Submit`，`Ack`、`Fill` 与撤单分支尚未实现。动笔写状态机之前，先把完整的订单生命周期和异常回报在纸上推演清楚。下面这 11 条合成事件，把交易系统 OMS 里最常踩坑的五种边界压缩进了同一条时间线：

```text
seq  event             order_id  symbol     side  qty  price_fen  trade_id
 1   Submit            S1        600000.SH  Sell  300  1000       -
 2   Ack               S1        600000.SH  Sell  -    -          -
 3   Fill              S1        600000.SH  Sell  100  1000       T1
 4   CancelRequest     S1        600000.SH  Sell  -    -          -
 5   Fill              S1        600000.SH  Sell  100  1000       T2
 6   Fill              S1        600000.SH  Sell  100  1000       T2
 7   CancelConfirmed   S1        600000.SH  Sell  100  -          -
 8   Submit            B1        600000.SH  Buy   100  990        -
 9   Fill              B1        600000.SH  Buy   100  990        T3
10   Ack               B1        600000.SH  Buy   -    -          -
11   Submit            S2        600000.SH  Sell  400  1000       -
```

期初条件与前面相同：现金 `100,000` 分，无挂单；`600000.SH` 昨仓 `500` 股；`000001.SZ` 昨仓 `200` 股（全过程未涉及，始终不变）。忽略税费，成交金额即时入账；每个 `Fill` 的 `qty` 是本次新增成交量，`CancelConfirmed` 的 `qty` 是本次确认撤掉的余量。

### 7.1 逐条状态与账本演进（`600000.SH` + 全账户资金）

| seq | 发生了什么 | 订单状态 | 总持仓 | 可卖 | 卖出冻结 | 现金余额（分） | 买入冻结（分） | 账本与状态解释 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 0 | 初始状态 | — | 500 | 500 | 0 | 100000 | 0 | 昨仓 500，无挂单 |
| 1 | `Submit S1` 卖 300 @1000 | `Pending` | 500 | 200 | 300 | 100000 | 0 | 冻结 300 股，总持仓不变 |
| 2 | `Ack S1` | `Accepted` | 500 | 200 | 300 | 100000 | 0 | 推进状态，绝不重复冻结 |
| 3 | `Fill S1` 100 @1000 `T1` | `Partial` | 400 | 200 | 200 | 200000 | 0 | `today_sell` +100，冻结 -100，入账 100,000 |
| 4 | `CancelRequest S1` | `CancelPending` | 400 | 200 | 200 | 200000 | 0 | 仅记录撤单意图，剩余 200 继续冻结 |
| 5 | `Fill S1` 100 @1000 `T2` | `CancelPending` | 300 | 200 | 100 | 300000 | 0 | 撤单途中继续成交，状态保持 `CancelPending` |
| 6 | `Fill S1` 100 @1000 `T2` | `CancelPending` | 300 | 200 | 100 | 300000 | 0 | 同一 `(S1, T2)` 重发，幂等忽略 |
| 7 | `CancelConfirmed S1` 100 | `Canceled` | 300 | 300 | 0 | 300000 | 0 | 确认撤掉余下 100 股，释放冻结恢复可卖 |
| 8 | `Submit B1` 买 100 @990 | `Pending` | 300 | 300 | 0 | 300000 | 99000 | 按限价冻结 99,000 分，可用现金 201,000 |
| 9 | `Fill B1` 100 @990 `T3` | `Filled` | 400 | 300 | 0 | 201000 | 0 | 先全成：`today_buy` +100，可卖仍 300 |
| 10 | `Ack B1` | `Filled` | 400 | 300 | 0 | 201000 | 0 | 迟到确认不能让终态 `Filled` 倒退 |
| 11 | `Submit S2` 卖 400 @1000 | `Rejected` | 400 | 300 | 0 | 201000 | 0 | 今买 100 不可卖，仅 300 可卖，本地拒单 |

### 7.2 这 11 条事件浓缩的五个状态机边界

把上面这张表压缩一下，未来实现完整 OMS 时真正要防的其实就是五类事故：

1. **卖出成交时，“可卖量”为什么保持不变？**  
   看 `seq=3`：卖单提交时已经提前把 300 股从可卖转移到 `frozen_sell`。成交 100 股时，`today_sell` 加 100、`frozen_sell` 减 100，代入公式 $\text{sellable} = \text{yesterday} - \text{today\_sell} - \text{frozen\_sell}$ 恰好抵消。可卖量只在**挂单冻结**和**撤单解冻**时变化，不会在成交时再被扣一次。
2. **撤单是三个独立阶段，不是瞬间动作。**  
   发起撤单申请（`CancelRequest`）、柜台接受申请、交易所确认原单剩余部分已撤（`CancelConfirmed`）是三件不同的事。只要还没收到最终的 `CancelConfirmed`，原单余量仍在撮合队列里，随时可能成交（如 `seq=5`）；如果收到的是 `CancelRejected`，不仅不能解冻，原单还要恢复成可继续成交的状态（此前已部分成交则回到 `Partial`）。
3. **成交回报必须按 `(order_id, trade_id)` 幂等去重。**  
   网络重传、断线重连拉取回报都可能把同一笔成交送来多次（`seq=5` 与 `seq=6` 的 `seq` 不同但同属 `(S1, T2)`）。`OrderManager` 通过 `seen_trades_[order_id]` 记录已入账的成交编号，即使同一回报重放十次，资金与持仓也完全不变；而不同订单之间仍允许各自使用相同的成交编号。
4. **回报可能乱序，状态只能单调前进；买单还要处理“成交价优于限价”。**  
   `seq=9` 与 `seq=10` 展示了异步系统里的经典乱序：`Fill` 跑在 `Ack` 前面。订单既然已经进入终态 `Filled`，迟到的 `Ack` 只能安全忽略，绝不能把状态倒退回 `Accepted`。另外，买单下单时按**限价**预冻结，成交时必须严格区分：**按限价解冻**（`fill_qty * request.limit_fen`），**按实际成交价扣款**（`fill_qty * event.price_fen`），成交价低于限价省下来的差额会自然退回到 `available_cash()`。
5. **总持仓与可卖量必须分开校验。**  
   `seq=11` 里账户总共有 400 股 `600000.SH`，但其中 100 股是 `B1` 当天买入的 `today_buy`。A 股 T+1 约束下 `sellable()` 只有 300 股，尝试卖出 400 股被 `check_order()` 拦截为 `InsufficientPosition`，返回 `Rejected` 且不留冻结。

## 8. 小结与下一步

到这里，最小交易内核的骨架已经立齐：

- **静态边界清晰**：只读的 `InstrumentCatalog` 管证券身份与步长；`Account` + `Position` 管共享现金、分证券持仓与 T+1 公式；`OrderRequest` / `Order` / `Event` 把委托契约、状态与事实拆开；纯函数 `check_order()` 管事前风控；`OrderManager` 作为唯一写入者收口改账。
- **动态规范明确**：通过 6 张双证券交错委托验证了 `Submit` 路径的隔离与共享，又用 11 条事件把撤单在途成交、重复回报、乱序确认和 T+1 拒单的账本演变全部手推了一遍。

下一步就是在 `OrderManager::apply()` 中把 `Ack`、`Fill`、`CancelRequest`、`CancelConfirmed` 和 `CancelRejected` 逐个实现出来，并补充覆盖 10 次重复回报、撤单被拒、成交价优于限价退款以及跨证券交错成交的回归测试。

## 三道自测

1. **只读查询陷阱**：为什么 `Account::position(id)` 要用 `find()` 找不到时返回零值副本 `Position{}`，而不是直接用 `positions[id]`？
2. **撤单后的余量**：一张卖 300 股的订单成交 100 股后撤单成功，此时 `order.remaining()` 返回多少？能不能仅靠 `remaining() > 0` 判断它还能继续成交？
3. **价差与解冻**：假设账户现金 100,000 分、冻结 0 分，提交一张买 200 股、限价 500 分的委托；随后成交 100 股，实际成交价 490 分。此时账户的现金余额、买入冻结和可用现金分别是多少分？

<details>
  <summary style="cursor:pointer;font-weight:600">展开答案与推导</summary>
  <ol>
    <li><strong>防止查询污染持仓表。</strong> <code>std::unordered_map::operator[]</code> 在键不存在时会默认构造并插入一条记录，且无法在 <code>const Account&amp;</code> 上调用；用 <code>find()</code> 返回值副本既保证只读安全，又不会在风控检查空仓卖出或查询未持仓标的时凭空建仓。</li>
    <li><strong>返回 200，不能。</strong> <code>remaining() = request.qty - filled</code> 统计的是原委托中未成交的股数，包含了已经撤销的部分。撤单确认后 <code>status</code> 已变为终态 <code>Canceled</code>，判断能否继续成交或是否还有冻结余量必须联合 <code>status</code>。</li>
    <li><strong>现金余额 51,000 分、买入冻结 50,000 分、可用现金 1,000 分。</strong> 下单时按限价冻结 <code>200 × 500 = 100,000</code> 分；成交 100 股后，按限价解冻 <code>100 × 500 = 50,000</code> 分（剩余冻结 50,000 分），按实际成交价扣款 <code>100 × 490 = 49,000</code> 分（现金余额 <code>100,000 - 49,000 = 51,000</code> 分），优于限价省下的 1,000 分立刻回到可用现金（<code>51,000 - 50,000 = 1,000</code> 分）。</li>
  </ol>
</details>

---

[系列首页]({{ '/trading-system/' | relative_url }}) · [配套代码仓库 ashare-trading-lab](https://github.com/LiuJiyu20000308/ashare-trading-lab)
