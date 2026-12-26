[**Up to 25% off Premium** for a limited time\
\
**Up to 25% off Premium** for a limited time](https://www.hellointerview.com/premium)

Search

⌘K

[Pricing](https://www.hellointerview.com/pricing)

Tutor

[Sign up free](https://www.hellointerview.com/login?callback_url=%2Flearn%2Fml-system-design%2Fproblem-breakdowns%2Fharmful-content) [Get Premium](https://www.hellointerview.com/premium)

###### Common Problems

# Harmful Content

By [Stefan Mai](https://www.linkedin.com/in/stefanmai/)·Published Apr 27, 2025·

medium

## Understanding the Problem

**🔍 What is [Facebook](https://www.facebook.com/)?**
Facebook is a social network centered around "posts" (messages). Users consume posts via a timeline composed of posts from users they follow or more recently, that the algorithm predicts they will enjoy. Posts can be replied, "liked", or "shared" (sometimes with commentary).

On a social network, people are free to express themselves via posts, comments, and other forms of content. Unfortunately, some of this content is harmful or offensive. While there exist social networks that are entirely open, most social networks moderate harmful content to comply with the law and ensure a positive experience for their users.

For this problem we're going to focus on Facebook's post moderation system.

## Problem Framing

We'll start by establishing a framing for the problem we're looking to solve. We want to clarify the problem and the constraints we're working under.

### Clarify the Problem

To start, we're going to ask the interviewer some questions that will help us clarify how the system will operate. There's a bit of an art to this: you want to be specific enough to get a clear picture of the problem, but you want to be efficient with your time and questions you ask your interviewer. For more senior candidates, making assumptions (and noting those assumptions you made) is a good way to show your independence for the interviewer.

Some example questions and interviewer answers (they might just ask you to make assumptions):

- Are posts text-only or can they include images, videos, or other media?
  - _Posts can include text, images, and videos, but let's focus on just images and text for this interview to keep things simple._
- What kind of content do we want to detect?
  - _We want to detect all harmful content: nudity, violence, all the way to terrorism and human trafficking._
- What happens if we find harmful content?
  - _Let's assume we can automatically remove content we're confident is harmful and demote likely harmful content. We also have a small team of moderators who can review content, but they will have limited capacity._
- What are the consequences of false positives and false negatives?
  - _We want to make sure people are free to express themselves, so we don't want to remove anything we aren't 95% confident is harmful. Users who have their content removed incorrectly will be unhappy and may leave the platform. On the other hand, users who are exposed to excessive harmful content may leave the platform if it hampers their experience._
- How quickly do we need to detect harmful content?
  - _Up to you! We want to minimize the harm caused._
- Do we have data available for the initial training or will we need to cold start?
  - _You can assume we have a small amount of labelled data (50k examples, 50% harmful and 50% benign) available for the initial training._
- Do we need to find harmful comments, or just posts?
  - _You're free to use comments, but we're only interested in posts._
- How many posts are made per day?
  - _Let's assume 1B posts per day._
- How common are harmful posts?
  - _Relatively rare, < 1% of posts are harmful. But with billions of posts per day this can add up._

Some things that we might realize here:

- We've established this is a multi-modal content classification problem.
- 95% precision is a threshold for automated deletion.
- We have a good idea of the scale of the problem and what type of data we're dealing with.

This should be enough to get us started!

We'll be taking notes on our whiteboard as we go along, but this is just to keep on the same page as our interviewer and not judged as a final product:

![](https://www.hellointerview.com/_next/static/media/WFkrizcdtBqT.25j9s2db4crd-.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Problem Clarification

### Establish a Business Objective

Next, we need to translate our problem into a business objective. The business objective is distinct from our loss function or ML objective: it's the end-goal the business cares about. We can think of much applied ML engineering as an optimization problem over a business objective.

For many teams they'll spend years optimizing the same objective and will have put a deep amount of thought into its construction. Strong candidates are able to reason through the problem and come up with a business objective that is both aligned with the business's goals and a good proxy for the ML problem.

### Bad Solution: Maximize the amount of harmful content removed

This objective is problematic because it incentivizes the system to flag as much content as possible, regardless of whether it's actually harmful. This would lead to excessive false positives, where legitimate content is incorrectly flagged and removed. Such an approach would frustrate users, potentially driving them away from the platform and damaging the user experience.

For classification problems, there will always be some amount of false positives and false negatives, our business objective should be cognizant of the tradeoffs.

### Bad Solution: Maximize the accuracy of our model

While this might seem like a tempting business objective, it's not actually a good idea. End-users and the business simply don't care about model performance: they care about the negative experiences associated with harmful content or incorrect removals of benign content. By setting our business objective to maximize "accuracy" we're not necessarily maximizing the quantities that users care about. Further, "accuracy" is a poor proxy for the harm here and subject to class imbalances and other issues we'll get into later.

### Good Solution: Maximize the amount of content removed, subject to precision guardrails

This business objective is slightly better because it has a built-in tradeoff between precision and recall (something "Maximize the amount of content removed" does not have).

We want to remove harmful content while minimizing false positives. By setting precision guardrails (e.g., "at least 95% of removed content must actually be harmful"), we ensure that users don't experience excessive censorship of legitimate content. However, this approach still focuses too much on content removal rather than user experience.

### Great Solution: Minimize the number of successful user reports of harmful content

This objective aligns well with user experience - if users aren't reporting harmful content, either it's not present or our system is catching it before users see it. This metric naturally balances precision and recall from a user-centric perspective. It also adapts to evolving definitions of harmful content based on what users actually report. And finally, it's _label-free_ meaning we don't need to have a dedicated team of moderators to measure this quantity.

On the flip side, user reports are not perfect: they may be adversarial (reporting benign content because the reporter disagrees with it) or they may be incorrect (reporting harmful content because the reporter is unfamiliar with the platform's policies).

Still, for a candidate without significant experience in content moderation this is a good business objective.

### Great Solution: Minimize the number of views of harmful content, subject to precision guardrails

This is an excellent objective because it focuses on the actual harm caused - exposure to harmful content. By minimizing views rather than just content, we prioritize catching the most widely-seen harmful content first. The precision guardrails ensure we don't overly restrict legitimate content. This approach also naturally prioritizes early detection of potentially viral harmful content, which could cause the most damage if left unchecked.

On the negative side: this metric will require us to label content on a regular basis in order to evaluate the quantity. This can get expensive and can be hard to get right. We'll talk about this more as we discuss evaluations.

Let's move forward with the last one: minimize the number of views of harmful content, subject to precision guardrails.

By moving our business objective to a higher level of abstraction, we're able to answer some questions that otherwise would be hard to answer. For example, "do we need to classify the content immediately or can we wait?" has an objective standard now: the longer we wait, the more views against potentially harmful content we're going to accumulate.

There's also a deep insight here. Harmful content becomes easier to detect the more people are exposed to it. Their behaviors (whether blocking, unliking, commenting, etc.) make the challenge of classification of any particular piece of content easier with time. We can exploit this in our solution!

### Decide on an ML Objective

With our business objective in mind, we can now decide on an ML objective. For this problem, it's obvious that we're looking for a binary classification: is this post harmful or not? We'll defer making decisions on the loss function until a bit later.

## High Level Design

Our high-level design for this problem will start with a simple classification pipeline. When posts are created (or, sometimes, when they are updated with new behavioral data), we'll classify them as a harmful or not. Our classifier will need to be calibrated by a layer which guarantees we meet our precision guardrails. Finally, we'll need to feed the output of our classification to a system which can take action to either delete the post, flag it for review, or some other action.

We can write this on the whiteboard as a communication aid, but we don't have to. The important thing is the interviewer is aware of the pieces involved and how they relate to one another.

Some candidates over-optimize for their whiteboard presentation at the expense of both their mental bandwidth and the interviewer's time — this is not a good tradeoff!

Using the whiteboard can be valuable as a communication aid, but don't stress over arrows and lines. Your job is just to get on the same page and minimize miscommunication.

![](https://www.hellointerview.com/_next/static/media/GlKEqhvqZGa3.30_yqetfbum-e.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Basic High Level Design

## Data and Features

Next we'll move to discuss the data and features we'll use to train our model. Data discussions can be some of the most time-consuming parts of an ML design interview so it's important to be strategic about what we discuss here.

For most problems, there is a theoretically infinite amount of data we can use to train our model. The challenge is that most of this data isn't actually that useful for the problem at hand. Senior+ candidates need to demonstrate they are capable of generating hypotheses about what data is actually useful and showing how they might prioritize the evaluation. It's less important that you're right about any given dataset, and more important that you're able to justify your choices.

### Training Data

There's three categories we might consider for training data:

#### Supervised Data

While we were clarifying requirements our interviewer mentioned we have a small amount of labelled data (50k examples, 50% harmful and 50% benign) available for the initial training. This is our most valuable dataset and we should use it!

There may be additional data available to use. For instance, there are plenty of NSFW (not safe for work) datasets available online. We may be able to use these to augment our training data, but it won't have any platform-specific features (more on this in a second) and we'll need to be careful that this doesn't introduce bias into our model.

We should also ask our interviewer if we'll have access to fresh labelled examples. There's a potential discussion here around data drift and how we'll evolve our model as the distribution of harmful content evolves. It's also important that we're providing the model "hard" cases that are prone to false negatives or false positives. Obviously harmful or benign content will be significantly less valuable to our model.

Data drift is a common cause of model performance degradation. If your interviewer asks you a question that sounds like "your model tested well but performance has gradually worsened over time", there's a good chance the root cause is drift!

#### Semi-Supervised Data

Beyond labelled data, we earlier talked about the possibility of using user reports as a business objective. These user reports also make a decent proxy label that is likely correlated with the true label.

We would expect that the volume of user reports would be significantly higher than the amount of labelled data we have (say 10M reports vs 50k labelled examples) which will be important for any larger models we wish to train.

#### Self-Supervised Data

One final thing we might note here is that user comments are a rich source of information. "Gross!", "I didn't want to see that", "This is disgusting" are all potentially useful signals for detecting harmful content.

It's hard to expect "gross!" to _always_ be a good signal for harmful content (it probably appears in many other contexts too), but a model trained to predict comments from the post body would learn substantially more useful representations for posts than a model trained on post bodies alone. And we'd expect to have orders of magnitude more posts with comments than we have of either labelled examples or semi-supervised data via user reports. This is a great way to get more information out of our data!

At Facebook, early image models were trained to predict tags on Instagram images. The resulting embeddings were surprisingly effective at capturing the semantics of the image and used across the company.

#### Class Imbalance

To round out our discussion of data, we need to address the elephant in the room: class imbalance. We mentioned earlier that harmful content is relatively rare (<1% of posts). This presents a significant challenge for our training process and experienced ML engineers will be quick to point this out.

If we were to train on the raw distribution of data, our model would likely learn to predict "not harmful" for everything and still achieve 99% accuracy!

For our solution, we'll use a combination of balanced sampling during training and loss weighting to fine-tune the precision-recall tradeoff, but for now we'll acknowledge this as an important consideration and earmark it for later discussion.

Our whiteboard is just for keeping notes at this stage and might look like this:

![](https://www.hellointerview.com/_next/static/media/Fu0T2aQ7UgGw.3e0i7awaa76on.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Datasets

### Features

With our datasets established, we'll need to think about what features we can use to train our model. Social networks are **rich** sources of information, which makes enumerating possible features a daunting task, especially given the time limitations. In order to move forward, we'll create some crude categorizations based on hypotheses about what might be useful.

Feature discussions are easily the biggest tarpit for candidates because there's just so much to talk about. Maintaining focus on the most impactful features, elaborating sufficiently that your interviewer sees your intent, and keeping moving are essential to a successful feature discussion.

#### Content Features

The features we expect to be the **most** informative are those directly related to the content of the policies: the text and image contents of the post. These necessarily are first-class features for our model and might be treated separately from the rest of the features.

While we could model aspects of the post distinctly (e.g. hashtags, topics, etc.) we're going to keep things high-level because we expect to use a powerful model that can learn these features implicitly.

So our two inputs are:

- The concatenated text input including the post body, hashtags, etc.
- A collection of images attached to the post

Now we have a **multi-modal** classification problem. If we didn't mention this earlier, now's a good time to mention it to your interviewer.

#### Behavioral Features

As we talked about earlier, we expect that _how users respond_ to posts might be just as valuable as the content of the post itself. There are a number of angles we can look at behaviors:

- How many comments that signal harmful content were there?
- How many negative reactions (angry reactions, hides, etc.) have been made on the post?
- What's the ratio of shares to views?

Behavioral features are fast-moving and subject to change, so modelling them as simple numeric signals is a good way to keep things simple. Each of these numeric features will need to be normalized and encoded to be useful for the model and will need to be corrected by the age of the post. We would expect that all posts at T=0 have 0 negative behaviors associated with them but that doesn't necessarily mean they're benign.

A simple solution is to use ratio like negative\_reactions\_per\_view or shares\_per\_view which will naturally correct for the age of the post. However, we need to be careful with posts that have very few views, as the ratios could be unstable or undefined. We can address this by using Bayesian averaging that incorporates a prior belief about the expected ratio. This ensures our features remain stable even when the denominator is very small or zero and distinguishes posts that may have had an "unlucky" first few views from those that have consistently received negative signals.

This discussion introduces an important fork for our design: if we use behavioral features we need to consider classification **not only when the post is created, but also later** as new behavioral inputs arrive.

This means we have some new problems to consider: how do we include these features in our training set? When do we trigger (re-)classification of the model? etc. We'll make a note of these to our interviewer to acknowledge them and defer the discussion for later when we discuss the inference process.

ML design interviews are chock full of potential rabbitholes. Some of them are productive and demonstrate depth to your interviewer, others tear you off the main thread and make it hard to complete the task.

**Earmarking** is a useful technique for managing this tradeoff — you make a verbal note (and perhaps write it on the whiteboard) to your interviewer that you'd expect to cover a specific topic later. You may not get the time, but by showing your interviewer that you're thinking about the implications, you're preventing a red-flag from being raised that you "missed it" without necessarily burning the time to completely resolve.

If your interviewer thinks it's important to go into, they'll probe with additional questions on the spot and you'll know it's a good place to dive in.

#### Creator Features

What the post contains and how the audience interacted with it will both be important signals, but we should expect that some users are more/less likely to **author** harmful content. But how can we represent this information?

There are two complementary approaches to realizing this:

##### User Embeddings

First, we want the full richness of the user's profile to be represented in the model. If a grandma is always posting in a fuzzy cat group she is probably less likely to post harmful content than the teenager who frequently posts in the "death videos" group.

One way for us to incorporate this information is to create an embedding of the user's profile and use that as a feature. So long as the embedding incorporates information relevant to the task of identifying harmful content, we can use it to make predictions. We'll talk more about training these embeddings in deep dive discussions.

##### User Contextual Features

But where embeddings can be powerful, they tend to be better at expressing averages than individual cases. If grandma suddenly goes on a rampage of posting harmful content, we'd like to be able to account for that.

The most simple way for us to do this is to record real-time tallies of important signals. For instance, we might count the number of reports, dislikes, or shares for each user. Like prior behavioral features, these need to be normalized to correct for the age of the user and the fact that some users are more active than others.

Hacked accounts and bots are also common sources of harmful content. We can use the same real-time tallies to provide those inputs to our model by adding features like account\_age or number\_of\_login\_countries to the model.

The combination of these two approaches gives us a reasonably comprehensive view of the user input: slow-but-rich embeddings that represent average historical activity, combined with fast-but-noisy real-time signals and tallies.

Our whiteboard might look like this:

![](https://www.hellointerview.com/_next/static/media/-000oOa_iumP.0zno1cxd5qw1l.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Features Whiteboard

## Modelling

Ok we've got an objective, we have data, and we've got features. Let's talk models.

### Benchmark Models

We'll want to start our model discussion by thinking about a simple baseline we might employ for this problem. In this case, a basic logistic regression model with our numeric and embedding features would probably make a good start. A logistic regression _won't_ implicitly model dependencies between features, so there's going to be a lot of potentially harmful content that it fails to detect. But it's lightning fast, explainable, and easily updatable to give us a good starting point to talk about tradeoffs.

Starting with a benchmark model helps to temper perceptions of overcomplicating your solution. It also shows maturity as an engineer: sometimes a simple solution is all you need!

### Model Selection

When selecting our model architecture, we need to consider several key requirements:

1. The ability to handle multiple modalities (text and images)
2. The capacity to incorporate behavioral and user features
3. Efficient inference to handle 1B posts per day
4. The ability to update predictions as new behavioral data arrives (and handle missing data when it hasn't arrived yet)

Let's look at some potential approaches:

### Bad Solution: Independent Unimodal Models

The simplest approach would be to train separate models for text and images, then combine their predictions using a max-pooling operation. This is a very common "classical" approach which was typical of ML systems before the advent of deep learning.

While this approach is simple and allows us to leverage pre-trained models directly, it has several drawbacks:

1. It can't capture interactions between modalities (e.g., an image that's benign on its own but harmful in context with text)
2. It makes it harder to incorporate behavioral and user features, especially as interactions with text or images
3. It requires running two separate models for every piece of content

### Good Solution: Late Fusion Model

A more sophisticated approach would be to use a late fusion architecture. We would:

1. Process text and images through separate encoders
2. Concatenate their embeddings along with behavioral and user features
3. Pass the combined representation through a simple classification model, like an MLP (multi-layer perceptron).

This approach allows for some interaction between modalities while still leveraging pre-trained models efficiently. It's also relatively simple to implement and maintain.

The main drawback is that the interactions between modalities are limited to the final layers, which might miss important cross-modal patterns.

### Great Solution: Multi-Modal Transformers

The state-of-the-art approach would be to use a multi-modal transformer architecture that can process text, images, and tabular features simultaneously. Models like [FLAVA](https://flava-model.github.io/) have shown impressive results on multi-modal tasks.

Key advantages:

1. True multi-modal learning with attention between all modalities
2. Ability to handle missing modalities naturally
3. Strong performance on zero-shot and few-shot tasks
4. Efficient handling of behavioral features through attention mechanisms

The main challenges are computational cost and complexity. We'll note this for follow-up in our inference discussion!

For our solution, we'll use a multi-modal transformer architecture. This gives us the best shot at catching subtle forms of harmful content and we'll address the performance challenges separately.

### Model Architecture

Our model architecture consists of three main components:

1. **Multi-modal Encoder**:
   - A vision transformer (ViT) for processing image patches
   - A text tokenizer and encoder for processing the post body, hashtags, etc.
   - Cross-attention layers to combine modalities
   - Additional embedding layers for behavioral and user features
2. **Lightweight Update Network**:


- A small network that can efficiently merge dense, behavioral inputs with the heavy content-specific embeddings
- Takes the original model's embedding and new behavioral features as input

3. **Classification Heads**:

   - Multiple classification heads for different tasks we'll engineer (talk about this in a second)
   - Shared representation layers to leverage common patterns
   - Calibration layer to ensure precision requirements are met

![](https://www.hellointerview.com/_next/static/media/J6nltnTcdskA.25_qvj3pkeqkt.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Model Architecture

### Loss Function

Our loss function needs to balance two main objectives:

1. **Classification Performance**: Binary cross-entropy loss for the main classification task which is used to discriminate between harmful and benign content.
2. **View-weighted Loss**: Our business objective is focused on content that gets views, not all content. We'll weight the loss by the potential view count to align with our business objective and focus on content that is more likely to be harmful _and_ viewed.

While it might be tempting to simply weight by the raw views of the content, this is not a good idea. Views on social networks are power-law distributed so you can have some content with hundreds of millions of views whereas other pieces get 0 views. This means the loss function will be dominated by the high-view content, leading to instability and a hard time learning the important patterns in the data.

Instead, we can add a small logarithmic term to the loss function that penalizes the model for missing high-view content. This is a simple and effective way to ensure the model pays attention to content that is more likely to be harmful _and_ viewed.

There's a feedback loop here: if our production model is removing content before it gets lots of views, we're going to bias the view weighting in our training data. We'll need to account for this by imputing the predicted views (likely requiring some sort of holdout).

#### Multi-Task Loss

Earlier we talked about the value of using user reports as a source of semi-supervision. We can incorporate this into our training by using a multi-task learning approach.

We'll train two separate heads, but note that we can engineer additional tasks as the system evolves:

1. **Primary Task**: Binary classification of harmful content with view-weighted BCE loss









```
L_primary = BCE(y_true, y_pred) * min(log(1+views), c)
```

2. **Report Prediction**: Predict the likelihood of user reports









```
L_reports = MSE(report_rate, predicted_report_rate)
```


The final loss is a weighted sum of these components:

```
L = α * L_primary + β * L_reports
```

where α and β are hyperparameters we can tune where we'll prefer the primary task by keeping α high.

When it comes to predictions from our production system, we'll ignore all heads except for our primary task.

This multi-task approach has several benefits:

1. It helps the model learn robust representations by forcing it to predict related tasks
2. It provides a way to leverage our semi-supervised data effectively
3. It gives us more diagnostics and a way to see how the model is "thinking"

Many candidates will opt to include a discussion about multi-class learning here where we try to predict the "type" of harmful content: nudity, violence, etc.

The typical way to do this is to apply a softmax to assign probabilities. We _don't_ want to do this here because harmful content can easily have multiple classes simultaneously.

A more correct formulation would be a multi-label classification. Having additional secondary classification heads for each label would give us a way to distinguish the different types of content and some additional diagnostic/explanatory value, provided our labels are accurate.

Our final diagram might look like this:

![](https://www.hellointerview.com/_next/static/media/ipNK9Dn-mtsw.0f58-f87z3fo3.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Multi-Task Architecture

## Inference and Evaluation

### Inference System

Bringing this model into production requires us to contend with two major challenges: scaling the compute necessary for 1B posts/day and triggering the model at the appropriate time. Let's talk about them both.

#### Scaling

Our multi-modal transformer is hefty and expensive, likely requiring expensive GPUs to run efficiently. To reduce the compute footprint, we can implement several optimization strategies. We can make the model as efficient as possible by using [Quantization-Aware Training](https://pytorch.org/blog/quantization-aware-training/) to quantize the model and reduce the memory required for each parameter. This approach maintains accuracy while significantly decreasing computational demands.

We can further optimize by employing caching for our encoders. Since a non-trivial number of posts will use identical images or text, we can avoid redundant forward passes by storing and reusing these encodings. This caching strategy provides substantial performance gains, especially for viral content or common phrases.

Another effective approach involves implementing a two-stage architecture for this problem. Rather than running our expensive model on all content, we can create a lightweight, distilled model using fewer features, trained in a teacher/student fashion to approximate the larger, more expensive model. This lightweight model serves as a filter to quickly identify obvious non-violations, allowing us to reserve the computational resources of our heavier model for only the content that requires deeper analysis. This cascading approach dramatically reduces overall computational requirements while maintaining detection quality. We also get a nice hyperparameter to dial up/down the resource consumption of our system!

![](https://www.hellointerview.com/_next/static/media/oIV5-vJSdLTq.3qnsg7ci6utbx.svg?dpl=9995f28eb68ac270192b378d208cb38bed3b0ad6)

Lightweight Model

#### Triggering

Our inference system needs to handle both initial classification and updates based on behavioral signals. Whenever a new post is created we'll run it through our lightweight model. If the score is high enough, we'll pass it to our heavy model for a final classification.

We also want to be able to re-trigger the model when important events happen: user reports, a significant number of views, disappointed comments, etc. Our two-staged approach with caching is well-suited for this because we can quickly re-classify content that has been updated and we don't need to recompute the parts of the model that haven't changed (i.e. the image and text encoders).

When re-triggering the model, we need to be careful about how we represent this in our dataset.

- **Positive Suppression**: If few positive examples are available with behavioral data (because they're removed by our system), our model will learn a false conclusion: that _any_ behavioral indicators are a sign that the content is benign.
- **Calibration**: Calibration is also trickier. We need to ensure our calibration layer is robust to the fact that we're re-triggering the model on the same content multiple times.

### Evaluation Framework

Once things are ready to go, we need to talk about evaluation. Our evaluation strategy has two imperatives: in online experiments, we want to prove that a new model is actually better at our business objective of reducing views of harmful content (subject to our guardrail). For our offline evaluations, we want statistics that are as predictive as possible towards these online results.

#### Online Evaluation

For our online evaluation, we'll run two models side-by-side (candidate and control) and take action only using one or the other. We need to compare their performance. This _necessarily_ involves additional labelling because we expect the two models to flag different regions of the content distribution.

If we were to randomly sample examples, we'd need a lot of samples in order to measure a prevalence below 1% with any precision. Instead, we can do [Importance Sampling](https://en.wikipedia.org/wiki/Importance_sampling) of impressions using the scores from each model.

Intuitively: we'd expect that most content scored .99 by either model is likely a positive, and that scored 0.0 is likely negative — so we don't need as many labels from these scores in order to get a good estimate. We can down-sample them for labelling and reweight them to remain unbiased for a cheap variance reduction.

We can also use some of our proxies like user reports, appeals, etc. to get a sense of the performance differences of the models.

#### Offline Evaluation

For offline evaluation, we'll run the models against our test sets and compare their performance. Good metrics to consider here are PR-AUC and Recall@Precision95: the former is a good, stable indicator of the overall strength of the model, whereas the latter is more closely aligned with the action threshold of our model (but with higher variance since it sits on a single point on the PR curve). We can also use an impression-weighted variant of these metrics to align with our business objective.

Some interviewers might be interested in us establishing that our model is fair to all users. We can partly cover this by evaluating the model's performance across different user groups to look for significant discrepancies. A more nuanced assessment of model bias and fairness will require a significantly deeper discussion!

## Deep Dives

In Deep Dives, we'll return to some of the topics we've deferred to discuss OR our interviewer might want to dive deeper into a specific topic. We left one topic out from our initial discussion: how we're going to train our user embeddings. Let's talk about that now.

### Embedding Models for Users

We talked earlier about using user embeddings to represent the user's profile. Our interviewer might want to know _how_ we're going to train these embeddings and there's plenty of options for us to talk about here.

For Facebook, generally accessible embedding features like world2vec (a play on word2vec) provide a drop-in solution for this problem (and also a hint that there's a lot of utility here!).

### Bad Solution: Simple Embedding Model

##### Approach

The simplest approach would be to use a simple embedding model that takes the user's ID and uses trains an embedding for the user alongside the model in a supervised fashion.

##### Challenges

This approach is simple and easy to implement, but it has several limitations that keep it from being effective:

1. **Cold Start**: New users won't have an embedding until they've posted something.
2. **Data Sparsity**: Users with very few posts will have unstable embeddings. Training against a single supervised objective or even our multi-task objective will be insufficient to get a good embedding.
3. **Overfitting**: The enormous number of parameters this adds to our model will make it prone to overfitting. It's "easier" for the model to memorize the users who have produced harmful content in the past than to learn general patterns which are more likely to generalize.

### Good Solution: Transductive Graph Embedding Models

##### Approach

Another approach is to use the social graph to train embeddings for the user. We can then use these embeddings as features for our model, learning from the essence of the user's social graph.

Our graph can be rich: we can include pages they follow, groups they're posting into, friends they have, etc. as edges in the graph for our model to learn.

At training time, we'll collect all of the potential users for which we want to create embeddings. We can then use an approach like [Graph Convolutional Networks](https://arxiv.org/abs/1609.02907) to train embeddings for the users.

At inference time, we'll use the embeddings to represents users for whom we have embeddings. When we don't have embeddings, we'll have to use average embeddings of all users (or friends, or some other empirically-derived proxy).

##### Challenges

The biggest limitation for this approach is that new users won't have an embedding until we've trained on their data. Imputing average embeddings reduces the quality of the embeddings and this effect cumulates over time, requiring constant retraining. This might be ok if we regularly retrain and apply limits to new users such that their likelihood of producing harmful content is low.

### Good Solution: Inductive Graph Embedding Models

##### Approach

A final approach would be to use an inductive approach to graph embedding models. We can use a model like [GraphSAGE](https://arxiv.org/abs/1706.02216) to train a model which outputs embeddings for a given user given their relationships in the graph.

At training time, we'll take a subgraph of the full social graph which includes the user and their immediate neighbors. We can then use this subgraph to train a model which can generalize to new users.

At inference time, we'll use the graph inputs to develop features which can be passed to the model to generate embeddings for new users. We'll need to cache these embeddings aggressively to avoid performance issues, but these embeddings will be generally useful for other applications across the platform.

##### Challenges

The biggest challenge for this approach is that it's more complex to implement, requires a substantially larger model, and has non-trivial inference costs. There's infrastructure we need to build to support this approach, but it maximizes our use of the social graph and allows us to use the embeddings for other applications across the platform.

## What is Expected at Each Level?

For this problem, mid-level engineers are going to be expected to demonstrate practical proficiency and a modest level of depth. They'll need to be able to frame the problem, decide on the most informative features, work through modelling tradeoffs, and speak to some of the implications in production. Generally speaking mid-level engineers will differentiate themselves by showcasing their ability to deliver a credibly-workable solution.

Senior-level engineers will take this a step deeper. Their expertise in feature engineering will be apparent from their choices of features to decisions on how to encode and represent. They'll have a broader toolkit to pull from in terms of modelling choices and will recognize many of the difficulties systems like this face in production (feedback loops, data drift, etc.).

Staff-level candidates will be expected to breeze through the straightforward aspects of the problem to focus their efforts on the most interesting/impactful areas. They'll have a solid understanding of some of the research in multi-modal models (even if it's not their specialty) and will be able to speak to the tradeoffs between different approaches. They'll volunteer many of the challenges that may be expected and will proactively lead deep dive discussions. Staff-level candidates usually also recognize the bottleneck of labelled data and often propose creative solutions to augment the data available to them or optimize the way it's collected.

Login to track your progress

[Next: Bot Detection](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/bot-detection)

How would you rate the quality of this article?

0.5 Stars1 Stars1.5 Stars2 Stars2.5 Stars3 Stars3.5 Stars4 Stars4.5 Stars5 Stars

## Comments

(44)

Your account is free and you can post anonymously if you choose.

Sort By

![Artem S.](https://lh3.googleusercontent.com/a/ACg8ocIH4_-KzQJOX70rhMEb0gPKbunYZxv0_HL04Ub5Prki8xXndWLNiw=s96-c)

Artem S.Top 5%

Top 5%

[• 1 year ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cma3qhlfl017fad08ic1tjqdp)

This is brilliant! I haven't seen such a level of depth and insight on any other interview prep platform / book.

34

![Asesh Shrestha](https://lh3.googleusercontent.com/a/ACg8ocJEoX8gY4fsYufukVANIYaD2IbDafnvVwaiTjhy76QHWaq2jA=s96-c)

Asesh ShresthaTop 5%

Top 5%

[• 1 year ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cma3xj4nf011sad08xe3fcqvs)

Awesome, please add more ML system design contents and practice problems too. Thanks

16

![Sergey Zinchenko](https://lh3.googleusercontent.com/a/ACg8ocLb-1qas74ksdYCqEFD6agXyL5nabCNaUdz0SHbNq6TU2v7_BFN=s96-c)

Sergey Zinchenko

[• 5 months ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmr826p0a1ige08adxbbd3wk6)

1. I think semi-supervised data is misleading here - there's semi-supervised learning and it is about absolutely different thing. Probably you should have used 'weak labels'. Also I see no principle difference between post comments and post reports - both can be viewed as weak labels or unsupervised data, report is essentially just a form of a comment.
2. I didn't get the need for QAT. Most companies don't train models from scratch, especially in QAT mode. It is much more common to fine-tune and only then quantize.
3. Distillation seems to be overkill for building filter model - it is quite capricious technique and it doesn't work well with all architectures. Why don't we start with simple logistic regression on top of simple embeddings? Most safe content is likely far from the decision boundary and collected activity will quickly make filter model (tuned on recall) precise enough to trigger the heavy model.
4. I'm surprised that you mentioned QAT but didn't mention batching / offline processing. I think this problem is a perfect case for delaying decision and processing posts in batch. It would dramatically increase GPU utilization.

5

A

alex.taylor07

[• 4 months ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmsmeu5jf36lh08adzt2fixvd)

Some really good points. I wonder if offline processing was not mentioned because they need to access harmful posts as soon as they reach the threshold for views/engagement. Tbf they go very deep on the modelling, but don't touch on the deployment/engineering

1

![Ping](https://lh3.googleusercontent.com/a/ACg8ocIav5mMIY1DWzXGTJi3GG9tvP41qlCV2uo6mHuXct6TE4_AcvU=s96-c)

Ping

[• 2 months ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmv778f9j29ag01ad4oxi808n)

Given the intro part, batching / offline processing seems to belong to ML infra side instead of ML sys design part, but I agree there is no harm mentioning them at all as they are so standard and common.

0

![Stefan Mai](https://hellointerview-files.s3.us-west-2.amazonaws.com/public-media/stefan-headshot_100.png)

Stefan Mai
Admin

Admin

[• 2 months ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmv77e0we242y01ad42y77iy2)

Typically the infra focus is lesser, but the implications are more important. E.g. when you trigger a model dictates a lot of decisions you need to make around how you organize training data, features (and their availability), even the optimizer's curse.

0

A

AwakePinkTarantula297

[• 1 year ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmcmjj0r501b3ad08ayirc1us)

Thanks for the great content here as I prepare for my E4 ML System Design interviews!

3

A

alex.taylor07

[• 4 months ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cmsmhf5jw3bb708adt77i8416)

How did your interview go?

0

R

RetiredEmeraldWolverine304Top 5%

Top 5%

[• 1 year ago](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#comment-cman8znix01azad07tf1dsglg)

For say building a bot detection system, would there be any major difference in the modelling section?

3

Reading Progress

On This Page

[Understanding the Problem](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#understanding-the-problem) [Problem Framing](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#problem-framing) [Clarify the Problem](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#clarify-the-problem) [Establish a Business Objective](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#establish-a-business-objective) [Decide on an ML Objective](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#decide-on-an-ml-objective) [High Level Design](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#high-level-design) [Data and Features](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#data-and-features) [Training Data](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#training-data) [Features](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#features) [Modelling](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#modelling) [Benchmark Models](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#benchmark-models) [Model Selection](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#model-selection) [Model Architecture](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#model-architecture) [Loss Function](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#loss-function) [Inference and Evaluation](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#inference-and-evaluation) [Inference System](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#inference-system) [Evaluation Framework](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#evaluation-framework) [Deep Dives](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#deep-dives) [Embedding Models for Users](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#embedding-models-for-users) [What is Expected at Each Level?](https://www.hellointerview.com/learn/ml-system-design/problem-breakdowns/harmful-content#what-is-expected-at-each-level)