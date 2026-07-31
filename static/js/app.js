// Netflix Audience Rating Classifier Frontend Application

document.addEventListener('DOMContentLoaded', () => {
    initTabs();
    initPresets();
    initForm();
});

// Tab navigation handler
function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.getAttribute('data-tab');
            
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));

            btn.classList.add('active');
            document.getElementById(tabId).classList.add('active');
        });
    });
}

// Preset content samples
const PRESETS = {
    'stranger-things': {
        type: 'TV Show',
        title: 'Stranger Things',
        director: 'The Duffer Brothers',
        release_year: 2016,
        duration: '4 Seasons',
        listed_in: 'TV Sci-Fi & Fantasy, TV Dramas, TV Horror',
        country: 'United States'
    },
    'bridgerton': {
        type: 'TV Show',
        title: 'Bridgerton',
        director: 'Shonda Rhimes',
        release_year: 2020,
        duration: '2 Seasons',
        listed_in: 'TV Dramas, Romantic TV Shows',
        country: 'United States'
    },
    'coco': {
        type: 'Movie',
        title: 'Coco',
        director: 'Lee Unkrich',
        release_year: 2017,
        duration: '105 min',
        listed_in: 'Children & Family Movies, Comedies, Music & Musicals',
        country: 'United States'
    },
    'squid-game': {
        type: 'TV Show',
        title: 'Squid Game',
        director: 'Hwang Dong-hyuk',
        release_year: 2021,
        duration: '1 Season',
        listed_in: 'International TV Shows, TV Action & Adventure, TV Thrillers',
        country: 'South Korea'
    },
    'dark-knight': {
        type: 'Movie',
        title: 'The Dark Knight',
        director: 'Christopher Nolan',
        release_year: 2008,
        duration: '152 min',
        listed_in: 'Action & Adventure, Sci-Fi & Fantasy',
        country: 'United States, United Kingdom'
    }
};

function setSelectValue(id, val) {
    const el = document.getElementById(id);
    if (!el) return;
    let found = false;
    for (let i = 0; i < el.options.length; i++) {
        if (el.options[i].value == val) {
            el.selectedIndex = i;
            found = true;
            break;
        }
    }
    if (!found) {
        const opt = document.createElement('option');
        opt.value = val;
        opt.textContent = val;
        opt.selected = true;
        el.appendChild(opt);
    }
}

function initPresets() {
    const chips = document.querySelectorAll('.chip');
    chips.forEach(chip => {
        chip.addEventListener('click', () => {
            const key = chip.getAttribute('data-preset');
            if (PRESETS[key]) {
                const data = PRESETS[key];
                setSelectValue('type', data.type);
                setSelectValue('title', data.title);
                setSelectValue('director', data.director);
                setSelectValue('release_year', data.release_year);
                setSelectValue('duration', data.duration);
                setSelectValue('listed_in', data.listed_in);
                setSelectValue('country', data.country);
            }
        });
    });
}

function initForm() {
    const form = document.getElementById('predictForm');
    const placeholder = document.getElementById('placeholderBox');
    const resultCard = document.getElementById('resultCard');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const payload = {
            type: document.getElementById('type').value,
            title: document.getElementById('title').value,
            director: document.getElementById('director').value,
            release_year: document.getElementById('release_year').value,
            duration: document.getElementById('duration').value,
            listed_in: document.getElementById('listed_in').value,
            country: document.getElementById('country').value
        };

        const submitBtn = form.querySelector('button[type="submit"]');
        submitBtn.innerHTML = 'Predicting Rating...';
        submitBtn.disabled = true;

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const resData = await response.json();
            
            if (resData.success) {
                renderResult(resData);
            } else {
                alert('Prediction Error: ' + (resData.error || 'Unknown error'));
            }
        } catch (err) {
            console.error(err);
            alert('Failed to connect to ML Prediction API backend.');
        } finally {
            submitBtn.innerHTML = 'Predict Audience Rating';
            submitBtn.disabled = false;
        }
    });
}

function renderResult(data) {
    const placeholder = document.getElementById('placeholderBox');
    const resultCard = document.getElementById('resultCard');

    placeholder.style.display = 'none';
    resultCard.style.display = 'block';

    const badge = document.getElementById('ratingBadge');
    badge.textContent = data.prediction;
    badge.style.backgroundColor = data.color || '#E50914';

    document.getElementById('confidenceText').textContent = `${data.confidence}% Confidence`;
    document.getElementById('ratingDesc').textContent = data.description;

    // Render Probabilities breakdown bars
    const probContainer = document.getElementById('probBarsContainer');
    probContainer.innerHTML = '';

    const probs = data.probabilities || {};
    let count = 0;
    for (const [cls, val] of Object.entries(probs)) {
        if (count >= 6) break; // top 6 probable classes
        const row = document.createElement('div');
        row.className = 'prob-row';
        row.innerHTML = `
            <div class="prob-label">
                <span>${cls}</span>
                <span>${val}%</span>
            </div>
            <div class="progress-track">
                <div class="progress-fill" style="width: ${val}%; background-color: ${data.prediction === cls ? data.color : '#3498db'};"></div>
            </div>
        `;
        probContainer.appendChild(row);
        count++;
    }
}
