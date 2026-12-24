---
layout: page
title: Technical Notes
permalink: /notes/
intro: Notes on C++, systems, algorithms, probability, and quantitative foundations.
description: Technical study notes by Jiyu Liu.
---

<p class="archive-context">These are learning records rather than polished tutorials. Older material is kept because it documents how my technical foundation developed.</p>

<a class="featured-note" href="{{ '/daily/' | relative_url }}">
  <span>Daily reading</span>
  <strong>每日一读</strong>
  <p>从熟悉的问题出发，跨学科学一个新原理，再用三道题检验理解。</p>
</a>

<a class="featured-note" href="{{ '/trading-system/' | relative_url }}">
  <span>12-week series</span>
  <strong>从一笔委托开始学 C++ 交易系统开发</strong>
  <p>12 周从零搭建本地可复现的 A 股 C++20 交易系统：多证券账本、OMS 状态机、风控、网络协议与断线对账。</p>
</a>

<a class="featured-note" href="{{ '/technical-notes/duckdb/' | relative_url }}">
  <span>Featured series</span>
  <strong>DuckDB 查询引擎源码笔记</strong>
  <p>8 个章节：Binder、优化器、向量化执行、Pipeline 调度、核心算子、内存管理与性能诊断。</p>
</a>

<div class="notes-list">
  {% assign visible_posts = site.posts | where_exp: 'post', 'post.portfolio_hidden != true' %}
  {% for post in visible_posts %}
    <article class="note-row">
      <time datetime="{{ post.date | date_to_xmlschema }}">{{ post.date | date: '%Y.%m.%d' }}</time>
      <div>
        <h2><a href="{{ post.url | relative_url }}">{{ post.title }}</a></h2>
        {% if post.tags %}<p>{{ post.tags | join: ' · ' }}</p>{% endif %}
      </div>
    </article>
  {% endfor %}
</div>
