---
layout: page
title: Technical Notes
permalink: /notes/
intro: Notes on C++, systems, algorithms, probability, and quantitative foundations.
description: Technical study notes by Jiyu Liu.
---

<nav class="notes-series" aria-label="Note series">
  <a href="{{ '/trading-system/' | relative_url }}">
    <strong>Trading System</strong>
    <span lang="zh-CN">C++ 交易系统开发 · 12 周实验记录</span>
  </a>
  <a href="{{ '/deep-learning/' | relative_url }}">
    <strong>Deep Learning</strong>
    <span lang="zh-CN">从神经网络到 Transformer · PyTorch 实践</span>
  </a>
  <a href="{{ '/vllm/' | relative_url }}">
    <strong>vLLM</strong>
    <span lang="zh-CN">从 KV Cache 到高吞吐推理服务</span>
  </a>
  <a href="{{ '/technical-notes/duckdb/' | relative_url }}">
    <strong>DuckDB</strong>
    <span lang="zh-CN">查询引擎源码 · 从 Binder 到向量化执行</span>
  </a>
  <a href="{{ '/daily/' | relative_url }}">
    <strong>Daily Reading</strong>
    <span lang="zh-CN">每日一读 · 跨学科笔记与三道自测题</span>
  </a>
</nav>

<p class="archive-context">These are learning records rather than polished tutorials. Older material is kept because it documents how my technical foundation developed.</p>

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
