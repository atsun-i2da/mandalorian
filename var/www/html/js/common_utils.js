// ************************************************************************************************************************
// common_utils.js
// ************************************************************************************************************************

// ========================================================================================================================
/**
 * fetch wrapper
 * 
 * @param {Object}                  params
 * @param {string}                  params.url
 * @param {string}                  [params.method = 'GET']
 * @param {Object|null}             [params.headers = null]
 * @param {*}                       [params.body = null]
 * @param {'text'|'json'|'blob'}    [params.response_type = 'text']
 * @param {Function|null}           [params.on_success =null]
 * @param {Function|null}           [params.on_error =null]
 */
function __fetch_request({url,method='GET', headers=null, body=null, response_type='text', on_success=null, on_error=null}) {
    
    let request_url         = url;
    const request_method    = method.toLowerCase();
    const is_get            = request_method == 'get';
    const options           = {method :request_method};
    
    // body
    if (!is_get && body != null) options.body   = body;
    
    // URL queries
    // GET + URLSearchParams → query string
    if (is_get && body instanceof URLSearchParams) {
        const qs            = body.toString();
        if (qs) request_url += (request_url.includes('?') ? '&' : '?') + qs;
    }
    
    // headers
    // text/plain, application/json は、呼び出し元で明示的に指定する
    if      (headers)                                       options.headers = headers;
    else if (!is_get && body instanceof URLSearchParams)    options.headers = {'Content-Type' : 'application/x-www-form-urlencoded; charset=UTF-8'};
    
    
    fetch(request_url, options)
    .then(response => {
        if (!response.ok) {
            const err       = new Error('HTTP ' + response.status + ' ' + response.statusText);
            err.response    = response;
            throw err;
        }
        
        // response_type に応じて解釈方法を選択
        switch (response_type) {
            case 'json' :return response.json();
            case 'blob' :return response.blob();
            case 'text' :
            default     :return response.text();
        }
    })
    .then(data => {
        if (on_success) on_success(data);
    })
    .catch(error => {
        if (on_error) on_error(error);
        else console.error('[fetch_request error]', error);
    });
}

// ========================================================================================================================
/**
 * fetch wrapper の JSON API用ラッパー
 * 
 * headers の Content-Type に application/json を挿入
 * response_type が未指定なら json を指定
 */
function __fetch_request_json(params) {
    
    let headers             = params.headers ? Object.assign({}, params.headers) : {};
    headers['Content-Type'] = 'application/json';
    
    __fetch_request({
        url             :params.url,
        method          :params.method          || 'POST',
        headers         :headers,
        body            :JSON.stringify(params.body),
        response_type   :params.response_type   || 'json',
        on_success      :params.on_success      || null,
        on_error        :params.on_error        || null,
    });
}